"""Tests for DAG-based multi-agent orchestration."""

import threading

import pytest

from agentmeshai.agent import Agent
from agentmeshai.event_log import EventLog, ReplayMismatchError
from agentmeshai.guardrails import BudgetGuard
from agentmeshai.models import AgentConfig, EventType, RunStatus, ToolSchema
from agentmeshai.orchestrator import (
    CycleError,
    Orchestrator,
    TaskNode,
    UndefinedDependencyError,
)
from agentmeshai.registry import ToolRegistry
from tests.test_agent import FakeClient, FakeResponse, text_block, tool_use_block


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def config(name: str, **overrides) -> AgentConfig:
    settings = {
        "name": name,
        "model": "claude-opus-5",
        "system_prompt": f"You are {name}.",
        "max_steps": 10,
        "max_cost_usd": None,
        "max_wall_clock_seconds": None,
        "requires_approval_for": [],
    }
    settings.update(overrides)
    return AgentConfig(**settings)


def node(node_id: str, goal: str, depends_on=None, **cfg) -> TaskNode:
    return TaskNode(
        id=node_id,
        agent_config=config(node_id, **cfg),
        goal_template=goal,
        depends_on=list(depends_on or []),
    )


def registry(calls=None) -> ToolRegistry:
    reg = ToolRegistry()

    def search_web(query: str) -> dict:
        if calls is not None:
            calls.append(query)
        return {"query": query, "hits": ["a hit"]}

    reg.register(
        ToolSchema(
            name="search_web",
            description="Search the web.",
            params={"query": {"type": "string"}},
            required=["query"],
        ),
        search_web,
    )
    return reg


def answering_factory(answers: dict, *, recorder=None, **agent_kwargs):
    """An agent factory whose model answers with `answers[node.id]`."""

    def factory(task_node, tool_registry):
        if recorder is not None:
            recorder.setdefault(task_node.id, []).append(
                task_node.goal_template
            )
        client = FakeClient(
            [FakeResponse([text_block(answers[task_node.id])], "end_turn")]
        )
        return Agent(
            task_node.agent_config,
            tool_registry,
            client=client,
            sleep_fn=lambda _: None,
            **agent_kwargs,
        )

    return factory


def goal_capturing_factory(answers: dict, seen: dict):
    """Like answering_factory, but records the rendered goal each agent got."""

    def factory(task_node, tool_registry):
        client = FakeClient(
            [FakeResponse([text_block(answers[task_node.id])], "end_turn")]
        )
        agent = Agent(
            task_node.agent_config,
            tool_registry,
            client=client,
            sleep_fn=lambda _: None,
        )
        original_run = agent.run

        def run(goal, *args, **kwargs):
            seen[task_node.id] = goal
            return original_run(goal, *args, **kwargs)

        agent.run = run  # type: ignore[method-assign]
        return agent

    return factory



def stateful_factory(responses_by_node: dict, gated: tuple = ()):
    """Reuse one client per node across agent rebuilds.

    Orchestrator.resume() rebuilds a node's agent, and a factory that
    minted a fresh canned queue each time would re-serve responses the run
    already consumed. A real client is stateless — the conversation is
    rebuilt from the event log — so the queue must persist per node.
    """
    clients: dict = {}

    def factory(task_node, tool_registry):
        client = clients.setdefault(
            task_node.id, FakeClient(list(responses_by_node[task_node.id]))
        )
        cfg = task_node.agent_config
        if task_node.id in gated:
            cfg.requires_approval_for = ["search_web"]
        return Agent(cfg, tool_registry, client=client, sleep_fn=lambda _: None)

    return factory


# ---------------------------------------------------------------------------
# Graph construction and validation
# ---------------------------------------------------------------------------


def test_add_task_and_length() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a")).add_task(node("b", "do b"))

    assert len(orchestrator) == 2
    assert sorted(orchestrator.tasks) == ["a", "b"]


def test_duplicate_task_id_is_rejected() -> None:
    orchestrator = Orchestrator().add_task(node("a", "do a"))

    with pytest.raises(ValueError, match="already in this graph"):
        orchestrator.add_task(node("a", "again"))


def test_validate_accepts_a_well_formed_graph() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("research", "Research agents"))
    orchestrator.add_task(
        node("write", "Write up {research.output}", depends_on=["research"])
    )

    orchestrator.validate()  # must not raise


def test_validate_rejects_a_missing_dependency() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("write", "Write", depends_on=["research"]))

    with pytest.raises(UndefinedDependencyError) as excinfo:
        orchestrator.validate()

    assert excinfo.value.node_id == "write"
    assert excinfo.value.missing == ["research"]
    assert "do not exist" in str(excinfo.value)


def test_validate_rejects_a_placeholder_for_an_unknown_node() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("write", "Write up {ghost.output}"))

    with pytest.raises(UndefinedDependencyError, match="interpolates"):
        orchestrator.validate()


def test_validate_rejects_a_placeholder_that_is_not_a_dependency() -> None:
    """Interpolating a node you do not wait for reads an answer that may
    not exist yet."""
    orchestrator = Orchestrator()
    orchestrator.add_task(node("research", "Research"))
    orchestrator.add_task(node("write", "Write up {research.output}"))

    with pytest.raises(UndefinedDependencyError) as excinfo:
        orchestrator.validate()

    assert excinfo.value.missing == ["research"]
    assert "does not depend on" in str(excinfo.value)


def test_cycle_detection_raises_a_clear_error() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a", depends_on=["c"]))
    orchestrator.add_task(node("b", "do b", depends_on=["a"]))
    orchestrator.add_task(node("c", "do c", depends_on=["b"]))

    with pytest.raises(CycleError) as excinfo:
        orchestrator.validate()

    message = str(excinfo.value)
    assert "cycle" in message.lower()
    assert "->" in message
    assert set(excinfo.value.cycle) <= {"a", "b", "c"}
    assert len(excinfo.value.cycle) >= 3


def test_two_node_cycle_is_detected() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a", depends_on=["b"]))
    orchestrator.add_task(node("b", "do b", depends_on=["a"]))

    with pytest.raises(CycleError):
        orchestrator.validate()


def test_self_dependency_is_a_cycle() -> None:
    orchestrator = Orchestrator().add_task(
        node("a", "do a", depends_on=["a"])
    )

    with pytest.raises(CycleError):
        orchestrator.validate()


def test_run_validates_before_running_anything() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a", depends_on=["b"]))
    orchestrator.add_task(node("b", "do b", depends_on=["a"]))

    with pytest.raises(CycleError):
        orchestrator.run(registry())


# ---------------------------------------------------------------------------
# Topological ordering
# ---------------------------------------------------------------------------


def test_topological_order_groups_independent_nodes() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "a"))
    orchestrator.add_task(node("b", "b"))
    orchestrator.add_task(node("c", "c", depends_on=["a", "b"]))

    assert orchestrator.topological_order() == [["a", "b"], ["c"]]


def test_topological_order_of_a_chain_is_one_per_level() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "a"))
    orchestrator.add_task(node("b", "b", depends_on=["a"]))
    orchestrator.add_task(node("c", "c", depends_on=["b"]))

    assert orchestrator.topological_order() == [["a"], ["b"], ["c"]]


# ---------------------------------------------------------------------------
# Placeholder substitution
# ---------------------------------------------------------------------------


def test_render_goal_substitutes_dependency_output() -> None:
    task = node("write", "Write up {research.output} clearly")

    assert (
        task.render_goal({"research": "agents are useful"})
        == "Write up agents are useful clearly"
    )


def test_render_goal_marks_a_missing_output_explicitly() -> None:
    task = node("write", "Write up {research.output}")

    assert task.render_goal({}) == "Write up [no output produced]"


def test_render_goal_handles_several_placeholders() -> None:
    task = node("write", "{a.output} then {b.output} then {a.output}")

    assert task.render_goal({"a": "A", "b": "B"}) == "A then B then A"


# ---------------------------------------------------------------------------
# A three-node linear chain
# ---------------------------------------------------------------------------


def test_linear_chain_passes_outputs_downstream() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("research", "Research multi-agent systems"))
    orchestrator.add_task(
        node(
            "analyze",
            "Analyze these findings: {research.output}",
            depends_on=["research"],
        )
    )
    orchestrator.add_task(
        node(
            "write",
            "Write a summary of this analysis: {analyze.output}",
            depends_on=["analyze"],
        )
    )

    seen: dict = {}
    orchestrator._agent_factory = goal_capturing_factory(
        {
            "research": "FINDINGS",
            "analyze": "ANALYSIS",
            "write": "SUMMARY",
        },
        seen,
    )

    results = orchestrator.run(registry())

    assert set(results) == {"research", "analyze", "write"}
    assert all(
        state.status is RunStatus.COMPLETE for state in results.values()
    )
    assert results["write"].final_answer == "SUMMARY"

    # Each node received its predecessor's actual answer.
    assert seen["research"] == "Research multi-agent systems"
    assert seen["analyze"] == "Analyze these findings: FINDINGS"
    assert seen["write"] == "Write a summary of this analysis: ANALYSIS"


def test_chain_records_into_one_shared_log() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("research", "Research"))
    orchestrator.add_task(
        node("write", "Write {research.output}", depends_on=["research"])
    )
    orchestrator._agent_factory = answering_factory(
        {"research": "FINDINGS", "write": "SUMMARY"}
    )

    log = EventLog(run_id="orchestration-1")
    orchestrator.run(registry(), event_log=log)

    # One log holds both agents' events, in a single ordered sequence.
    assert len(log) > 0
    assert [event.seq for event in log.get_events()] == list(range(len(log)))
    assert {event.agent_name for event in log.get_events()} == {
        "research",
        "write",
    }

    # Yet each node's events remain individually addressable.
    research_events = orchestrator.events_for(log, "research")
    write_events = orchestrator.events_for(log, "write")
    assert research_events and write_events
    assert len(research_events) + len(write_events) == len(log)
    assert {e.agent_name for e in research_events} == {"research"}


def test_each_node_state_carries_only_its_own_events() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a"))
    orchestrator.add_task(node("b", "do b", depends_on=["a"]))
    orchestrator._agent_factory = answering_factory({"a": "A", "b": "B"})

    results = orchestrator.run(registry())

    assert {e.agent_name for e in results["a"].events} == {"a"}
    assert {e.agent_name for e in results["b"].events} == {"b"}


def test_chain_writes_a_single_replayable_file(tmp_path) -> None:
    path = tmp_path / "orchestration.jsonl"
    orchestrator = Orchestrator(event_log_path=path)
    orchestrator.add_task(node("research", "Research"))
    orchestrator.add_task(
        node("write", "Write {research.output}", depends_on=["research"])
    )
    orchestrator._agent_factory = answering_factory(
        {"research": "FINDINGS", "write": "SUMMARY"}
    )

    orchestrator.run(registry())
    reloaded = EventLog.from_jsonl(path)

    assert len(reloaded) > 0
    assert {e.agent_name for e in reloaded.get_events()} == {
        "research",
        "write",
    }


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


def test_independent_nodes_overlap_in_the_shared_log() -> None:
    """Two independent nodes must genuinely run at the same time.

    A barrier proves it: neither model call can return until both are
    in flight, so a sequential implementation would time out rather than
    quietly pass.
    """
    barrier = threading.Barrier(2, timeout=5)

    def barrier_factory(task_node, tool_registry):
        class BarrierMessages:
            def __init__(self) -> None:
                self.calls: list = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                barrier.wait()  # both nodes must reach here together
                return FakeResponse(
                    [text_block(f"{task_node.id} done")], "end_turn"
                )

        class BarrierClient:
            def __init__(self) -> None:
                self.messages = BarrierMessages()

        return Agent(
            task_node.agent_config,
            tool_registry,
            client=BarrierClient(),
            sleep_fn=lambda _: None,
        )

    orchestrator = Orchestrator(agent_factory=barrier_factory)
    orchestrator.add_task(node("alpha", "do alpha"))
    orchestrator.add_task(node("beta", "do beta"))

    log = EventLog(run_id="orchestration-1")
    results = orchestrator.run(registry(), event_log=log)

    assert results["alpha"].status is RunStatus.COMPLETE
    assert results["beta"].status is RunStatus.COMPLETE

    alpha = orchestrator.events_for(log, "alpha")
    beta = orchestrator.events_for(log, "beta")
    alpha_span = (alpha[0].timestamp, alpha[-1].timestamp)
    beta_span = (beta[0].timestamp, beta[-1].timestamp)

    # The two nodes' event time ranges overlap: neither finished before the
    # other started.
    assert alpha_span[0] <= beta_span[1] and beta_span[0] <= alpha_span[1]


def test_concurrent_nodes_interleave_in_the_shared_log() -> None:
    """The shared log is one ordered sequence, not two concatenated runs."""
    barrier = threading.Barrier(2, timeout=5)

    def barrier_factory(task_node, tool_registry):
        class Messages:
            def __init__(self) -> None:
                self.calls: list = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                barrier.wait()
                return FakeResponse(
                    [text_block(f"{task_node.id} done")], "end_turn"
                )

        class Client:
            def __init__(self) -> None:
                self.messages = Messages()

        return Agent(
            task_node.agent_config,
            tool_registry,
            client=Client(),
            sleep_fn=lambda _: None,
        )

    orchestrator = Orchestrator(agent_factory=barrier_factory)
    orchestrator.add_task(node("alpha", "do alpha"))
    orchestrator.add_task(node("beta", "do beta"))

    log = EventLog(run_id="orchestration-1")
    orchestrator.run(registry(), event_log=log)

    names = [event.agent_name for event in log.get_events()]
    # Sequence numbers are unique and contiguous despite concurrent writers.
    assert [e.seq for e in log.get_events()] == list(range(len(log)))
    # Both agents appear before either finishes: the names are not two
    # unbroken blocks.
    assert names.count("alpha") > 0 and names.count("beta") > 0
    first_block = names[: names.index(names[-1])]
    assert len(set(first_block)) == 2 or names != sorted(
        names, key=lambda n: 0 if n == names[0] else 1
    )


def test_shared_log_sequence_numbers_stay_unique_under_load() -> None:
    """Many concurrent writers must not collide on seq or lose events."""
    orchestrator = Orchestrator()
    answers = {}
    for index in range(8):
        node_id = f"n{index}"
        orchestrator.add_task(node(node_id, f"do {node_id}"))
        answers[node_id] = f"answer {index}"
    orchestrator._agent_factory = answering_factory(answers)

    log = EventLog(run_id="orchestration-1")
    results = orchestrator.run(registry(), event_log=log)

    assert len(results) == 8
    seqs = [event.seq for event in log.get_events()]
    assert len(seqs) == len(set(seqs)) == len(log)
    assert seqs == list(range(len(log)))


# ---------------------------------------------------------------------------
# Global budget
# ---------------------------------------------------------------------------


def expensive_factory(answers: dict):
    """Agents whose single call costs $30 but whose own ceiling is $100."""

    def factory(task_node, tool_registry):
        client = FakeClient(
            [
                FakeResponse(
                    [text_block(answers[task_node.id])],
                    "end_turn",
                    input_tokens=1_000_000,
                    output_tokens=1_000_000,
                )
            ]
        )
        return Agent(
            task_node.agent_config,
            tool_registry,
            client=client,
            sleep_fn=lambda _: None,
        )

    return factory


def test_global_budget_stops_the_run_no_agent_individually_exceeded() -> None:
    """Each agent stays under its own ceiling; together they blow the global one."""
    orchestrator = Orchestrator(budget_guard=BudgetGuard(max_cost_usd=50.0))
    answers = {}
    for node_id in ("first", "second", "third"):
        # Per-agent ceiling of $100 — a single $30 call never trips it.
        orchestrator.add_task(node(node_id, f"do {node_id}", max_cost_usd=100.0))
        answers[node_id] = f"{node_id} done"
    # Force sequential waves so the global ceiling is checked between nodes.
    orchestrator.add_task(
        node("second_dep", "unused", depends_on=["first"], max_cost_usd=100.0)
    )
    del orchestrator.tasks["second_dep"]
    orchestrator.tasks["second"].depends_on = ["first"]
    orchestrator.tasks["third"].depends_on = ["second"]
    orchestrator._agent_factory = expensive_factory(answers)

    log = EventLog(run_id="orchestration-1")
    results = orchestrator.run(registry(), event_log=log)

    # $30 each: first and second run, the third is never dispatched.
    assert set(results) == {"first", "second"}
    assert all(
        state.status is RunStatus.COMPLETE for state in results.values()
    )
    # No individual agent hit its own ceiling.
    assert all(state.total_cost_usd == pytest.approx(30.0) for state in results.values())
    assert all(
        EventType.BUDGET_EXCEEDED not in [e.type for e in state.events]
        for state in results.values()
    )

    # The orchestration recorded the global breach itself.
    breach = log.get_events()[-1]
    assert breach.type is EventType.BUDGET_EXCEEDED
    assert breach.agent_name == "orchestrator"
    assert breach.payload["limit"] == "cost_usd"
    assert breach.payload["limit_value"] == 50.0
    assert breach.payload["current_value"] == pytest.approx(60.0)
    assert breach.payload["pending_tasks"] == ["third"]


def test_global_budget_absent_by_default() -> None:
    orchestrator = Orchestrator()
    answers = {}
    for node_id in ("a", "b", "c"):
        orchestrator.add_task(node(node_id, f"do {node_id}"))
        answers[node_id] = node_id
    orchestrator.tasks["b"].depends_on = ["a"]
    orchestrator.tasks["c"].depends_on = ["b"]
    orchestrator._agent_factory = expensive_factory(answers)

    results = orchestrator.run(registry())

    assert set(results) == {"a", "b", "c"}


def test_an_agent_is_charged_only_its_own_spend() -> None:
    """A shared log must not make one agent see another's cost.

    Both nodes spend $30. If the second were charged the log's running
    total it would see $60 and trip its own $100 ceiling; charged its own
    spend, it completes.
    """
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a", max_cost_usd=100.0))
    orchestrator.add_task(node("b", "do b", depends_on=["a"], max_cost_usd=100.0))
    orchestrator._agent_factory = expensive_factory({"a": "A", "b": "B"})

    log = EventLog(run_id="orchestration-1")
    results = orchestrator.run(registry(), event_log=log)

    assert results["a"].status is RunStatus.COMPLETE
    assert results["b"].status is RunStatus.COMPLETE
    assert results["a"].total_cost_usd == pytest.approx(30.0)
    assert results["b"].total_cost_usd == pytest.approx(30.0)
    # The shared log still knows the true total for the global ceiling.
    assert log.total_cost_usd == pytest.approx(60.0)


def test_per_agent_budget_still_bites_inside_the_orchestration() -> None:
    """An agent's own ceiling halts it even when the global one is fine."""

    def factory(task_node, tool_registry):
        # Two turns: the first call costs $30, so the pre-flight check
        # before the second one trips this agent's $10 ceiling.
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "search_web", {"query": "x"})],
                    "tool_use",
                    input_tokens=1_000_000,
                    output_tokens=1_000_000,
                ),
                FakeResponse([text_block("never reached")], "end_turn"),
            ]
        )
        return Agent(
            task_node.agent_config,
            tool_registry,
            client=client,
            sleep_fn=lambda _: None,
        )

    orchestrator = Orchestrator(agent_factory=factory)
    orchestrator.add_task(node("greedy", "spend a lot", max_cost_usd=10.0))

    results = orchestrator.run(registry())

    assert results["greedy"].status is RunStatus.BUDGET_EXCEEDED
    assert results["greedy"].total_cost_usd == pytest.approx(30.0)
    assert results["greedy"].events[-1].type is EventType.BUDGET_EXCEEDED


def test_global_step_ceiling_limits_node_count() -> None:
    orchestrator = Orchestrator(budget_guard=BudgetGuard(max_steps=2))
    answers = {}
    for node_id in ("a", "b", "c"):
        orchestrator.add_task(node(node_id, f"do {node_id}"))
        answers[node_id] = node_id
    orchestrator.tasks["b"].depends_on = ["a"]
    orchestrator.tasks["c"].depends_on = ["b"]
    orchestrator._agent_factory = answering_factory(answers)

    results = orchestrator.run(registry())

    assert set(results) == {"a", "b"}


# ---------------------------------------------------------------------------
# Approval pauses
# ---------------------------------------------------------------------------


def gated_factory(gated_node: str, answers: dict, calls: list):
    """Agents where one node's task requires an approval-gated tool."""

    def factory(task_node, tool_registry):
        if task_node.id == gated_node:
            client = FakeClient(
                [
                    FakeResponse(
                        [tool_use_block("tu_1", "search_web", {"query": "x"})],
                        "tool_use",
                    )
                ]
            )
            cfg = task_node.agent_config
            cfg.requires_approval_for = ["search_web"]
        else:
            client = FakeClient(
                [FakeResponse([text_block(answers[task_node.id])], "end_turn")]
            )
            cfg = task_node.agent_config
        return Agent(
            cfg, tool_registry, client=client, sleep_fn=lambda _: None
        )

    return factory


def test_a_paused_node_is_returned_with_its_status() -> None:
    calls: list = []
    orchestrator = Orchestrator()
    orchestrator.add_task(node("gated", "needs approval"))
    orchestrator.add_task(node("free", "no approval needed"))
    orchestrator._agent_factory = gated_factory("gated", {"free": "FREE"}, calls)

    results = orchestrator.run(registry(calls))

    assert results["gated"].status is RunStatus.WAITING_APPROVAL
    assert results["free"].status is RunStatus.COMPLETE
    assert calls == []  # the gated tool never executed


def test_a_paused_node_blocks_its_dependents_without_deadlocking() -> None:
    calls: list = []
    orchestrator = Orchestrator()
    orchestrator.add_task(node("gated", "needs approval"))
    orchestrator.add_task(
        node("downstream", "Use {gated.output}", depends_on=["gated"])
    )
    orchestrator._agent_factory = gated_factory(
        "gated", {"downstream": "NEVER"}, calls
    )

    results = orchestrator.run(registry(calls))

    assert results["gated"].status is RunStatus.WAITING_APPROVAL
    # The dependent never ran — it had no input to interpolate.
    assert "downstream" not in results


def test_paused_node_still_enqueues_with_a_shared_approval_manager() -> None:
    from agentmeshai.guardrails import ApprovalManager

    manager = ApprovalManager()
    calls: list = []

    def factory(task_node, tool_registry):
        cfg = task_node.agent_config
        cfg.requires_approval_for = ["search_web"]
        client = FakeClient(
            [
                FakeResponse(
                    [tool_use_block("tu_1", "search_web", {"query": "x"})],
                    "tool_use",
                )
            ]
        )
        return Agent(
            cfg,
            tool_registry,
            client=client,
            approval_manager=manager,
            sleep_fn=lambda _: None,
        )

    orchestrator = Orchestrator(agent_factory=factory)
    orchestrator.add_task(node("one", "do one"))
    orchestrator.add_task(node("two", "do two"))

    orchestrator.run(registry(calls))

    # One queue holds every paused call across the orchestration.
    pending = manager.list_pending()
    assert len(pending) == 2
    assert {request.run_id for request in pending} == {"task:one", "task:two"}


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_a_failed_node_blocks_its_dependents() -> None:
    def factory(task_node, tool_registry):
        if task_node.id == "broken":

            class Messages:
                calls: list = []

                def create(self, **kwargs):
                    raise ValueError("client exploded")

            class Client:
                def __init__(self) -> None:
                    self.messages = Messages()

            client = Client()
        else:
            client = FakeClient([FakeResponse([text_block("ok")], "end_turn")])
        return Agent(
            task_node.agent_config,
            tool_registry,
            client=client,
            sleep_fn=lambda _: None,
        )

    orchestrator = Orchestrator(agent_factory=factory)
    orchestrator.add_task(node("broken", "will fail"))
    orchestrator.add_task(
        node("downstream", "Use {broken.output}", depends_on=["broken"])
    )

    results = orchestrator.run(registry())

    assert results["broken"].status is RunStatus.FAILED
    assert "downstream" not in results


def test_an_unrelated_branch_still_runs_when_one_fails() -> None:
    def factory(task_node, tool_registry):
        if task_node.id == "broken":

            class Messages:
                calls: list = []

                def create(self, **kwargs):
                    raise ValueError("boom")

            class Client:
                def __init__(self) -> None:
                    self.messages = Messages()

            client = Client()
        else:
            client = FakeClient(
                [FakeResponse([text_block(f"{task_node.id} ok")], "end_turn")]
            )
        return Agent(
            task_node.agent_config,
            tool_registry,
            client=client,
            sleep_fn=lambda _: None,
        )

    orchestrator = Orchestrator(agent_factory=factory)
    orchestrator.add_task(node("broken", "will fail"))
    orchestrator.add_task(node("healthy", "will work"))

    results = orchestrator.run(registry())

    assert results["broken"].status is RunStatus.FAILED
    assert results["healthy"].status is RunStatus.COMPLETE


def test_empty_graph_runs_to_an_empty_result() -> None:
    assert Orchestrator().run(registry()) == {}


# ---------------------------------------------------------------------------
# Global budget is bounded inside a wave, not just between waves
# ---------------------------------------------------------------------------


def test_global_budget_bounds_a_wide_parallel_wave() -> None:
    """Ten independent $30 nodes against a $50 ceiling must not all run.

    Checking only between waves would let the whole wave launch blind and
    overshoot the ceiling several times over.
    """
    orchestrator = Orchestrator(
        budget_guard=BudgetGuard(max_cost_usd=50.0), max_workers=2
    )
    answers = {}
    for index in range(10):
        node_id = f"n{index}"
        orchestrator.add_task(node(node_id, f"do {node_id}", max_cost_usd=100.0))
        answers[node_id] = node_id
    orchestrator._agent_factory = expensive_factory(answers)

    log = EventLog(run_id="orchestration-1")
    results = orchestrator.run(registry(), event_log=log)

    # Bounded by what was in flight, not by the whole wave.
    assert len(results) < 10
    assert log.total_cost_usd <= 50.0 + 2 * 30.0
    # Not necessarily the last event: nodes already in flight when the
    # ceiling tripped keep writing after the breach is recorded.
    breaches = [
        event
        for event in log.get_events()
        if event.type is EventType.BUDGET_EXCEEDED
        and event.agent_name == "orchestrator"
    ]
    assert len(breaches) == 1
    assert breaches[0].payload["limit"] == "cost_usd"


def test_global_budget_is_checked_before_every_dispatch() -> None:
    """With one worker the ceiling is exact: no second node is launched."""
    orchestrator = Orchestrator(
        budget_guard=BudgetGuard(max_cost_usd=20.0), max_workers=1
    )
    answers = {}
    for node_id in ("a", "b", "c"):
        orchestrator.add_task(node(node_id, f"do {node_id}", max_cost_usd=100.0))
        answers[node_id] = node_id
    orchestrator._agent_factory = expensive_factory(answers)

    log = EventLog(run_id="orchestration-1")
    results = orchestrator.run(registry(), event_log=log)

    # One $30 node runs, then the ceiling stops the rest.
    assert len(results) == 1
    assert log.total_cost_usd == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Orchestration-level replay
# ---------------------------------------------------------------------------


def test_orchestration_replays_from_its_shared_log(tmp_path) -> None:
    """The whole multi-agent run reproduces from one recording."""
    path = tmp_path / "orchestration.jsonl"

    def build(**kwargs):
        orchestrator = Orchestrator(**kwargs)
        orchestrator.add_task(node("research", "Research agents"))
        orchestrator.add_task(
            node(
                "analyze",
                "Analyze {research.output}",
                depends_on=["research"],
            )
        )
        orchestrator.add_task(
            node("write", "Write {analyze.output}", depends_on=["analyze"])
        )
        return orchestrator

    original = build(event_log_path=path)
    original._agent_factory = answering_factory(
        {"research": "FINDINGS", "analyze": "ANALYSIS", "write": "SUMMARY"}
    )
    first = original.run(registry(), run_id="orchestration-1")

    # No canned responses at all: a replay that reached the client would fail.
    def empty_factory(task_node, tool_registry):
        return Agent(
            task_node.agent_config,
            tool_registry,
            client=FakeClient([]),
            sleep_fn=lambda _: None,
        )

    replayed_log = EventLog(run_id="orchestration-2")
    replayed = build(agent_factory=empty_factory).run(
        registry(), event_log=replayed_log, replay_from=path
    )

    assert set(replayed) == set(first) == {"research", "analyze", "write"}
    for node_id in first:
        assert replayed[node_id].status is first[node_id].status
        assert replayed[node_id].final_answer == first[node_id].final_answer
        assert len(replayed[node_id].events) == len(first[node_id].events)
    assert replayed_log.total_cost_usd == pytest.approx(
        EventLog.from_jsonl(path).total_cost_usd
    )


def test_orchestration_replay_diverges_on_a_changed_graph(tmp_path) -> None:
    """A changed goal is a call the recording never held."""
    path = tmp_path / "orchestration.jsonl"
    original = Orchestrator(event_log_path=path)
    original.add_task(node("research", "Research agents"))
    original._agent_factory = answering_factory({"research": "FINDINGS"})
    original.run(registry(), run_id="orchestration-1")

    changed = Orchestrator(
        agent_factory=lambda n, r: Agent(
            n.agent_config, r, client=FakeClient([]), sleep_fn=lambda _: None
        )
    )
    changed.add_task(node("research", "Research something else entirely"))

    with pytest.raises(ReplayMismatchError):
        changed.run(registry(), replay_from=path)


# ---------------------------------------------------------------------------
# Orchestration-level resume
# ---------------------------------------------------------------------------


def test_resume_continues_a_paused_orchestration() -> None:
    """A paused node is resumed and its blocked dependents then run."""
    calls: list = []
    orchestrator = Orchestrator(
        agent_factory=stateful_factory(
            {
                "gated": [
                    FakeResponse(
                        [tool_use_block("tu_1", "search_web", {"query": "x"})],
                        "tool_use",
                    ),
                    FakeResponse([text_block("GATED DONE")], "end_turn"),
                ],
                "downstream": [
                    FakeResponse([text_block("DOWNSTREAM DONE")], "end_turn")
                ],
            },
            gated=("gated",),
        )
    )
    orchestrator.add_task(node("gated", "needs approval"))
    orchestrator.add_task(
        node("downstream", "Use {gated.output}", depends_on=["gated"])
    )

    log = EventLog(run_id="orchestration-1")
    paused = orchestrator.run(registry(calls), event_log=log)

    assert paused["gated"].status is RunStatus.WAITING_APPROVAL
    assert "downstream" not in paused  # blocked while pending
    assert calls == []  # the gated tool has not run

    resumed = orchestrator.resume(
        paused,
        registry(calls),
        {"gated": True},
        event_log=log,
        resolver_notes={"gated": "approved by reviewer"},
    )

    assert resumed["gated"].status is RunStatus.COMPLETE
    assert resumed["gated"].final_answer == "GATED DONE"
    # The dependent finally ran, with the resumed node's answer available.
    assert resumed["downstream"].status is RunStatus.COMPLETE
    assert resumed["downstream"].final_answer == "DOWNSTREAM DONE"
    assert calls == ["x"]  # the gated tool ran once, after approval

    # The decision is in the same shared log as everything else.
    types = [event.type for event in log.get_events()]
    assert EventType.APPROVAL_GRANTED in types


def test_resume_of_a_denied_node_still_unblocks_dependents() -> None:
    orchestrator = Orchestrator(
        agent_factory=stateful_factory(
            {
                "gated": [
                    FakeResponse(
                        [tool_use_block("tu_1", "search_web", {"query": "x"})],
                        "tool_use",
                    ),
                    FakeResponse([text_block("PROCEEDED WITHOUT")], "end_turn"),
                ],
                "downstream": [FakeResponse([text_block("OK")], "end_turn")],
            },
            gated=("gated",),
        )
    )
    orchestrator.add_task(node("gated", "needs approval"))
    orchestrator.add_task(
        node("downstream", "Use {gated.output}", depends_on=["gated"])
    )

    log = EventLog(run_id="orchestration-1")
    paused = orchestrator.run(registry(), event_log=log)
    resumed = orchestrator.resume(
        paused, registry(), {"gated": False}, event_log=log
    )

    assert resumed["gated"].status is RunStatus.COMPLETE
    assert resumed["gated"].final_answer == "PROCEEDED WITHOUT"
    assert resumed["downstream"].status is RunStatus.COMPLETE
    assert EventType.APPROVAL_DENIED in [e.type for e in log.get_events()]


def test_resume_rejects_a_node_that_is_not_paused() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a"))
    orchestrator._agent_factory = answering_factory({"a": "A"})

    log = EventLog(run_id="orchestration-1")
    results = orchestrator.run(registry(), event_log=log)

    with pytest.raises(KeyError, match="not waiting"):
        orchestrator.resume(results, registry(), {"a": True}, event_log=log)


def test_resume_does_not_rerun_completed_nodes() -> None:
    """Nodes already finished keep their result; only the rest advance."""
    orchestrator = Orchestrator(
        agent_factory=stateful_factory(
            {
                "gated": [
                    FakeResponse(
                        [tool_use_block("tu_1", "search_web", {"query": "x"})],
                        "tool_use",
                    ),
                    FakeResponse([text_block("GATED")], "end_turn"),
                ],
                "free": [FakeResponse([text_block("FREE")], "end_turn")],
            },
            gated=("gated",),
        )
    )
    orchestrator.add_task(node("gated", "needs approval"))
    orchestrator.add_task(node("free", "independent"))

    log = EventLog(run_id="orchestration-1")
    paused = orchestrator.run(registry(), event_log=log)
    assert paused["free"].status is RunStatus.COMPLETE

    resumed = orchestrator.resume(
        paused, registry(), {"gated": True}, event_log=log
    )

    # `free` is carried through untouched, not run a second time.
    assert resumed["free"] is paused["free"]
    assert resumed["gated"].status is RunStatus.COMPLETE


# ---------------------------------------------------------------------------
# last_event_log — resuming without having planned ahead
# ---------------------------------------------------------------------------


def test_last_event_log_is_set_when_run_creates_its_own_log() -> None:
    """run() with no event_log= must still leave a way to get at the log."""
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a"))
    orchestrator._agent_factory = answering_factory({"a": "A"})

    assert orchestrator.last_event_log is None  # nothing yet
    orchestrator.run(registry())

    assert orchestrator.last_event_log is not None
    assert len(orchestrator.last_event_log) > 0
    assert {e.agent_name for e in orchestrator.last_event_log.get_events()} == {"a"}


def test_last_event_log_is_the_caller_supplied_log_when_given_one() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a"))
    orchestrator._agent_factory = answering_factory({"a": "A"})

    log = EventLog(run_id="mine")
    orchestrator.run(registry(), event_log=log)

    assert orchestrator.last_event_log is log


def test_resuming_via_last_event_log_without_having_planned_ahead() -> None:
    """The scenario the fix exists for: call run() plainly, still resume."""
    orchestrator = Orchestrator(
        agent_factory=stateful_factory(
            {
                "gated": [
                    FakeResponse(
                        [tool_use_block("tu_1", "search_web", {"query": "x"})],
                        "tool_use",
                    ),
                    FakeResponse([text_block("GATED DONE")], "end_turn"),
                ],
            },
            gated=("gated",),
        )
    )
    orchestrator.add_task(node("gated", "needs approval"))

    # No event_log= passed here — the old gotcha.
    paused = orchestrator.run(registry())
    assert paused["gated"].status is RunStatus.WAITING_APPROVAL

    resumed = orchestrator.resume(
        paused,
        registry(),
        {"gated": True},
        event_log=orchestrator.last_event_log,
    )

    assert resumed["gated"].status is RunStatus.COMPLETE
    assert resumed["gated"].final_answer == "GATED DONE"


def test_last_event_log_is_updated_by_resume_too() -> None:
    orchestrator = Orchestrator()
    orchestrator.add_task(node("a", "do a"))
    orchestrator._agent_factory = answering_factory({"a": "A"})

    first_log = EventLog(run_id="first")
    orchestrator.run(registry(), event_log=first_log)
    assert orchestrator.last_event_log is first_log

    second_log = EventLog(run_id="second")
    orchestrator.add_task(node("a2", "do a2"))
    orchestrator._agent_factory = answering_factory({"a": "A", "a2": "A2"})
    orchestrator.resume({}, registry(), {}, event_log=second_log)

    assert orchestrator.last_event_log is second_log
