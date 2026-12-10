"""DAG-based multi-agent coordination.

An :class:`Orchestrator` runs a graph of :class:`TaskNode` s: each node is one
agent with its own goal, and edges are data dependencies — a node's goal can
interpolate the answers its dependencies produced. Nodes whose dependencies
are all satisfied run concurrently.

The whole orchestration records into **one** shared
:class:`~agentmeshai.event_log.EventLog`. That is the point rather than an
implementation detail: a multi-agent run is only replayable if the log holds
the interleaving of every agent, not a pile of per-agent logs that cannot be
put back in order. Events stay attributable per node through their run ids.
"""

from __future__ import annotations

import re
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .agent import Agent
from .context_compression import ContextOptimizer
from .event_log import EventLog, PathLike
from .guardrails import ApprovalManager, BudgetExceededError, BudgetGuard
from .models import AgentConfig, Event, EventType, RunState, RunStatus
from .registry import ToolRegistry
from .router import ModelRouter

__all__ = [
    "CycleError",
    "Orchestrator",
    "OrchestratorError",
    "TaskNode",
    "UndefinedDependencyError",
]

#: Matches ``{node_id.output}`` placeholders in a goal template.
_PLACEHOLDER = re.compile(r"\{([A-Za-z0-9_\-]+)\.output\}")


class OrchestratorError(Exception):
    """Base class for graph problems found before anything runs."""


class CycleError(OrchestratorError):
    """Raised when the task graph contains a dependency cycle.

    Attributes:
        cycle: The node ids that form the cycle, in order.
    """

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        super().__init__(
            f"Task graph contains a cycle: {' -> '.join(cycle)}. "
            f"A cycle can never become runnable, since every node in it "
            f"waits on another node in it."
        )


class UndefinedDependencyError(OrchestratorError):
    """Raised when a node depends on, or interpolates, a node that is absent.

    Attributes:
        node_id: The node holding the bad reference.
        missing: The ids it referenced that do not exist.
    """

    def __init__(self, node_id: str, missing: list[str], reason: str) -> None:
        self.node_id = node_id
        self.missing = missing
        super().__init__(
            f"Task {node_id!r} {reason}: {sorted(missing)}. "
            f"Add those tasks, or correct the reference."
        )


@dataclass
class TaskNode:
    """One agent's task within the graph.

    Attributes:
        id: Unique id for this node, used in dependencies and placeholders.
        agent_config: Configuration for the agent that runs this task.
        goal_template: The goal, which may interpolate a dependency's answer
            with ``{node_id.output}``.
        depends_on: Ids of nodes that must finish before this one starts.
    """

    id: str
    agent_config: AgentConfig
    goal_template: str
    depends_on: list[str] = field(default_factory=list)

    def placeholders(self) -> set[str]:
        """Return the node ids this task's goal interpolates."""
        return set(_PLACEHOLDER.findall(self.goal_template))

    def render_goal(self, outputs: dict[str, Optional[str]]) -> str:
        """Fill in ``{node_id.output}`` placeholders.

        Args:
            outputs: Final answers of completed nodes, by node id.

        Returns:
            The goal with each placeholder replaced by the referenced
            node's answer. A dependency that produced no answer renders as
            an explicit marker rather than the empty string, so a
            downstream agent is told the input is missing instead of
            silently reading a blank.
        """

        def substitute(match: re.Match[str]) -> str:
            answer = outputs.get(match.group(1))
            return answer if answer is not None else "[no output produced]"

        return _PLACEHOLDER.sub(substitute, self.goal_template)


class Orchestrator:
    """Runs a DAG of agents, sharing one event log and one global budget.

    Attributes:
        tasks: Nodes by id, in insertion order.
        budget_guard: Ceiling across the whole orchestration, checked in
            addition to each agent's own.
    """

    def __init__(
        self,
        *,
        budget_guard: Optional[BudgetGuard] = None,
        agent_factory: Optional[Callable[[TaskNode, ToolRegistry], Agent]] = None,
        client: Any = None,
        approval_manager: Optional[ApprovalManager] = None,
        context_optimizer: Optional[ContextOptimizer] = None,
        router: Optional[ModelRouter] = None,
        max_workers: Optional[int] = None,
        event_log_path: Optional[PathLike] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create an orchestrator.

        Args:
            budget_guard: Ceiling for the orchestration as a whole. Without
                one, only per-agent ceilings apply.
            agent_factory: Builds the agent for a node. The default builds a
                standard :class:`~agentmeshai.agent.Agent` from the node's
                config; override to inject clients, caches, or allowlists.
            client: Anthropic client handed to the default factory. Ignored
                by a node that ends up routed (see ``router``).
            approval_manager: Shared across every node, so one queue holds
                every paused call in the orchestration.
            context_optimizer: Shared across every node built by the
                default factory, so one run-level metrics file holds every
                node's tool-result compressions. Omitted (the default)
                means no node in this orchestration compresses tool
                results.
            router: Shared across every node built by the default factory,
                so one router's settings (and, if configured, one metrics
                file) govern every node's model choice. Omitted (the
                default) means every node talks directly to ``client``,
                exactly as before routing existed.
            max_workers: Thread pool size. Defaults to the number of nodes
                that can run at once.
            event_log_path: JSONL file for the shared log.
            time_fn: Monotonic clock, injectable for tests.
        """
        self.tasks: dict[str, TaskNode] = {}
        self.budget_guard = budget_guard or BudgetGuard()
        self.approval_manager = approval_manager
        self.context_optimizer = context_optimizer
        self.router = router
        self.max_workers = max_workers
        self.event_log_path = event_log_path
        self._agent_factory = agent_factory
        self._client = client
        self._time_fn = time_fn

        #: The EventLog most recently used by run() or resume(). Set even
        #: when the caller didn't supply one, so a paused orchestration can
        #: still be resumed later without having to have planned ahead —
        #: run() itself returns only the results, not the log, so this is
        #: the only way to get at it after the fact.
        self.last_event_log: Optional[EventLog] = None

    # -- graph -------------------------------------------------------------

    def add_task(self, node: TaskNode) -> "Orchestrator":
        """Add a node to the graph.

        Args:
            node: The task to add.

        Returns:
            This orchestrator, so calls can be chained.

        Raises:
            ValueError: If a node with the same id is already present.
        """
        if node.id in self.tasks:
            raise ValueError(
                f"Task {node.id!r} is already in this graph. Node ids must be "
                f"unique — they are how dependencies and placeholders refer "
                f"to results."
            )
        self.tasks[node.id] = node
        return self

    def validate(self) -> None:
        """Check the graph is runnable before any agent starts.

        Raises:
            UndefinedDependencyError: If a node depends on or interpolates
                an id that is not in the graph, or interpolates a node it
                does not declare as a dependency — that node's answer is
                not guaranteed to exist when this one runs.
            CycleError: If the graph contains a dependency cycle.
        """
        for node in self.tasks.values():
            missing = [dep for dep in node.depends_on if dep not in self.tasks]
            if missing:
                raise UndefinedDependencyError(
                    node.id, missing, "depends on tasks that do not exist"
                )

            referenced = node.placeholders()
            unknown = [ref for ref in referenced if ref not in self.tasks]
            if unknown:
                raise UndefinedDependencyError(
                    node.id, unknown, "interpolates tasks that do not exist"
                )

            undeclared = [
                ref for ref in referenced if ref not in set(node.depends_on)
            ]
            if undeclared:
                raise UndefinedDependencyError(
                    node.id,
                    undeclared,
                    "interpolates tasks it does not depend on, so their "
                    "output may not exist yet",
                )

        self._detect_cycle()

    def topological_order(self) -> list[list[str]]:
        """Return node ids grouped into waves that can run concurrently.

        Returns:
            A list of levels; every node in a level has all its
            dependencies satisfied by earlier levels.

        Raises:
            CycleError: If the graph cannot be fully ordered.
        """
        remaining = {
            node_id: set(node.depends_on) for node_id, node in self.tasks.items()
        }
        levels: list[list[str]] = []

        while remaining:
            ready = sorted(
                node_id for node_id, deps in remaining.items() if not deps
            )
            if not ready:
                raise CycleError(self._find_cycle(remaining))
            levels.append(ready)
            for node_id in ready:
                del remaining[node_id]
            for deps in remaining.values():
                deps.difference_update(ready)

        return levels

    def _detect_cycle(self) -> None:
        """Raise :class:`CycleError` if the graph cannot be ordered."""
        self.topological_order()

    def _find_cycle(self, remaining: dict[str, set[str]]) -> list[str]:
        """Walk the unresolvable remainder to name one concrete cycle."""
        start = sorted(remaining)[0]
        seen: list[str] = []
        node = start
        while node not in seen:
            seen.append(node)
            candidates = sorted(remaining.get(node, set()) & set(remaining))
            if not candidates:
                break
            node = candidates[0]
        if node in seen:
            return seen[seen.index(node) :] + [node]
        return seen

    # -- execution ---------------------------------------------------------

    def run(
        self,
        shared_tool_registry: ToolRegistry,
        *,
        run_id: Optional[str] = None,
        event_log: Optional[EventLog] = None,
        replay_from: Optional[PathLike] = None,
    ) -> dict[str, RunState]:
        """Run the graph and return each node's final state.

        Nodes are run in dependency waves; every node in a wave runs
        concurrently on a thread pool. Before each wave the global budget is
        checked, and a node's goal has its placeholders filled from the
        answers its dependencies produced.

        A node that ends in anything but ``COMPLETE`` blocks its dependents:
        they have no input to interpolate, so they are not run and do not
        appear in the result. A node that pauses on ``WAITING_APPROVAL`` is
        returned with that status and the orchestration moves on rather than
        blocking a thread on a human.

        Args:
            shared_tool_registry: Tools available to every agent.
            run_id: Id for the orchestration as a whole.
            event_log: Shared log to record into. Created when omitted —
                either way, the log actually used is saved as
                :attr:`last_event_log` before any agent runs, so a paused
                node can still be resumed even if you didn't plan ahead and
                keep your own reference.
            replay_from: A recording of a previous orchestration to replay
                instead of making real calls. Every node serves its model
                and tool responses from it, so the whole multi-agent run
                reproduces. Each node reads the recording independently, so
                a diverged node raises rather than silently reading another
                node's responses.

        Returns:
            The state of every node that ran, by node id. Nodes skipped for
            an unsatisfied dependency, or never reached because the global
            budget ran out, are absent.

        Raises:
            OrchestratorError: If the graph is invalid.
        """
        self.validate()

        orchestration_id = run_id or str(uuid.uuid4())
        log = event_log if event_log is not None else EventLog(
            path=self.event_log_path, run_id=orchestration_id
        )
        self.last_event_log = log
        return self._execute(
            shared_tool_registry,
            log,
            orchestration_id,
            replay_from=replay_from,
        )

    def resume(
        self,
        results: dict[str, RunState],
        shared_tool_registry: ToolRegistry,
        approvals: dict[str, bool],
        *,
        event_log: EventLog,
        run_id: Optional[str] = None,
        resolver_notes: Optional[dict[str, str]] = None,
    ) -> dict[str, RunState]:
        """Resolve paused nodes and carry the orchestration on.

        Nodes that paused on ``WAITING_APPROVAL`` are resumed with the
        decisions given, and the graph then continues — including the
        dependents that were blocked while their input was pending.

        Args:
            results: The partial results :meth:`run` returned.
            shared_tool_registry: Tools available to every agent.
            approvals: Decision per paused node id.
            event_log: The shared log the paused orchestration wrote to.
                Required — resuming into a fresh log would lose the history
                the paused nodes need to rebuild their conversations.
            run_id: Id for the orchestration as a whole.
            resolver_notes: Optional per-node reason for the decision.

        Returns:
            Every node's state, the previously paused ones now continued.

        Raises:
            KeyError: If a decision names a node that is not paused.
        """
        self.validate()
        self.last_event_log = event_log
        notes = resolver_notes or {}
        carried = dict(results)

        for node_id, approved in approvals.items():
            state = carried.get(node_id)
            if state is None or state.status is not RunStatus.WAITING_APPROVAL:
                raise KeyError(
                    f"Task {node_id!r} is not waiting on an approval "
                    f"(status: {state.status.value if state else 'not run'})."
                )
            agent = self._build_agent(self.tasks[node_id], shared_tool_registry)
            carried[node_id] = agent.resume(
                state,
                approved,
                resolver_note=notes.get(node_id, ""),
                approval_manager=self.approval_manager,
                event_log=event_log,
            )

        return self._execute(
            shared_tool_registry,
            event_log,
            run_id or str(uuid.uuid4()),
            seed=carried,
        )

    def _execute(
        self,
        registry: ToolRegistry,
        log: EventLog,
        orchestration_id: str,
        *,
        replay_from: Optional[PathLike] = None,
        seed: Optional[dict[str, RunState]] = None,
    ) -> dict[str, RunState]:
        """Run every node whose dependencies are satisfied, wave by wave."""
        started = self._time_fn()
        results: dict[str, RunState] = dict(seed or {})
        outputs: dict[str, Optional[str]] = {
            node_id: state.final_answer
            for node_id, state in results.items()
            if state.status is RunStatus.COMPLETE
        }
        completed = set(outputs)

        def within_budget(pending: list[str]) -> bool:
            """Check the global ceiling, recording a breach against the run."""
            try:
                self.budget_guard.check(
                    log.total_cost_usd, len(results), self._time_fn() - started
                )
            except BudgetExceededError as err:
                log.append(
                    Event(
                        type=err.event_type,
                        agent_name="orchestrator",
                        payload={**err.to_payload(), "pending_tasks": pending},
                        run_id=orchestration_id,
                    )
                )
                return False
            return True

        for level in self.topological_order():
            runnable = [
                node_id
                for node_id in level
                if node_id not in results
                and set(self.tasks[node_id].depends_on) <= completed
            ]
            if not runnable:
                continue

            wave, budget_ok = self._dispatch(
                runnable, registry, log, outputs, within_budget, replay_from
            )
            for node_id, state in wave.items():
                results[node_id] = state
                if state.status is RunStatus.COMPLETE:
                    completed.add(node_id)
                    outputs[node_id] = state.final_answer

            if not budget_ok:
                break

        return results

    def _dispatch(
        self,
        node_ids: list[str],
        registry: ToolRegistry,
        log: EventLog,
        outputs: dict[str, Optional[str]],
        within_budget: Callable[[list[str]], bool],
        replay_from: Optional[PathLike],
    ) -> tuple[dict[str, RunState], bool]:
        """Run one wave with bounded concurrency, stopping on a breach.

        The global ceiling is re-checked before *every* dispatch, not only
        between waves. A wave of N independent nodes launched blind would
        otherwise overshoot the ceiling by the whole wave's spend; here the
        overshoot is bounded by what is already in flight, which is the most
        any check can promise — a call already issued cannot be un-spent.

        Returns:
            The wave's results, and whether the budget still allows more.
        """
        results: dict[str, RunState] = {}
        pending = list(node_ids)
        workers = self.max_workers or len(pending) or 1

        if workers == 1:
            while pending:
                if not within_budget(pending):
                    return results, False
                node_id = pending.pop(0)
                results[node_id] = self._run_node(
                    node_id, registry, log, outputs, replay_from
                )
            return results, True

        budget_ok = True
        with ThreadPoolExecutor(max_workers=workers) as pool:
            in_flight: dict[Any, str] = {}
            while in_flight or (pending and budget_ok):
                while pending and budget_ok and len(in_flight) < workers:
                    if not within_budget(pending):
                        budget_ok = False
                        break
                    node_id = pending.pop(0)
                    in_flight[
                        pool.submit(
                            self._run_node,
                            node_id,
                            registry,
                            log,
                            outputs,
                            replay_from,
                        )
                    ] = node_id

                if not in_flight:
                    break

                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    node_id = in_flight.pop(future)
                    # result() re-raises: a genuinely unexpected failure — a
                    # diverged replay, say — belongs to the caller, not
                    # buried in a per-node status.
                    results[node_id] = future.result()

        return results, budget_ok

    def _run_node(
        self,
        node_id: str,
        registry: ToolRegistry,
        log: EventLog,
        outputs: dict[str, Optional[str]],
        replay_from: Optional[PathLike] = None,
    ) -> RunState:
        """Build the agent for one node and run it against the shared log."""
        node = self.tasks[node_id]
        agent = self._build_agent(node, registry)
        return agent.run(
            node.render_goal(outputs),
            run_id=self._node_run_id(node_id),
            event_log=log,
            replay_from=replay_from,
        )

    def _build_agent(self, node: TaskNode, registry: ToolRegistry) -> Agent:
        """Construct the agent for a node."""
        if self._agent_factory is not None:
            return self._agent_factory(node, registry)
        return Agent(
            node.agent_config,
            registry,
            client=self._client,
            approval_manager=self.approval_manager,
            context_optimizer=self.context_optimizer,
            router=self.router,
        )

    @staticmethod
    def _node_run_id(node_id: str) -> str:
        """Return the run id used for one node's events in the shared log."""
        return f"task:{node_id}"

    def events_for(self, log: EventLog, node_id: str) -> list[Event]:
        """Return one node's events out of the shared log.

        Args:
            log: The shared orchestration log.
            node_id: The node to filter for.

        Returns:
            That node's events, in order.
        """
        return log.get_events(self._node_run_id(node_id))

    def __len__(self) -> int:
        return len(self.tasks)

    def __repr__(self) -> str:
        return f"Orchestrator(tasks={sorted(self.tasks)})"
