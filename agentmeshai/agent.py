"""The single-agent execution loop.

:class:`Agent` is where the other modules meet: it drives a conversation with
the model, resolves tool calls through the registry, cache, and executor, and
submits to the guards before every step. Everything it does is recorded to an
:class:`~agentmeshai.event_log.EventLog`, and that recording is enough to
replay the whole run without issuing a single real call.

Two invariants make replay work, and both are load-bearing:

* **The model response is normalized to a plain dict before anything else
  touches it.** The loop, the message history, and the request hash all read
  that dict, never the SDK object — so a replayed turn builds a
  byte-identical next request and therefore hashes identically.
* **A :class:`~agentmeshai.event_log.ReplayLog` is consulted as an oracle,
  never used as the run's log.** The replayed run writes its own fresh event
  log, so a replay produces the same event sequence as the original rather
  than the original's events plus its own.
"""

from __future__ import annotations

import json
import time
import urllib.error
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from context_optimizer.cache_control import (
    place_cache_control,
    place_system_cache_control,
)

from .context_compression import ContextOptimizer
from .event_log import (
    EventLog,
    PathLike,
    ReplayDivergenceError,
    ReplayLog,
    ReplayMismatchError,
    hash_input,
)
from .router import ModelRouter, normalize_anthropic_response
from .guardrails import (
    ApprovalManager,
    ApprovalRequiredError,
    BudgetExceededError,
    BudgetGuard,
    PermissionDeniedError,
    PermissionGuard,
)
from .models import (
    AgentConfig,
    Event,
    EventType,
    RunState,
    RunStatus,
    ToolResult,
)
from .registry import (
    SafeToolExecutor,
    ToolCache,
    ToolNotFoundError,
    ToolRegistry,
    requires_approval,
)

__all__ = [
    "Agent",
    "DEFAULT_LLM_BACKOFF_BASE_SECONDS",
    "DEFAULT_LLM_MAX_RETRIES",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_MAX_TOKENS",
]

#: Output ceiling for a single model call. Comfortably below the threshold
#: where a non-streaming request risks an HTTP timeout.
DEFAULT_MAX_TOKENS = 16_000

#: Model calls one run may make before it is stopped regardless of budget.
#: A config with every ceiling set to ``None`` would otherwise loop forever
#: against a model that keeps asking for tools.
DEFAULT_MAX_ITERATIONS = 50

#: Retries after a model call's first attempt, for a transient failure —
#: mirrors `SafeToolExecutor`'s own default for tool calls.
DEFAULT_LLM_MAX_RETRIES = 2

#: First backoff delay for a retried model call; each further retry
#: doubles it — mirrors `SafeToolExecutor.backoff_base_seconds`'s default.
DEFAULT_LLM_BACKOFF_BASE_SECONDS = 0.5


class Agent:
    """Runs one agent to completion, recording everything it does.

    Attributes:
        config: The agent's configuration.
        registry: Tools this agent can call.
        budget_guard: Ceilings enforced before every model call.
        permission_guard: Allowlist enforced before every tool call.
        executor: Runs tools without letting their failures escape.
        cache: Reuses tool results within a single run.
    """

    def __init__(
        self,
        config: AgentConfig,
        tool_registry: ToolRegistry,
        *,
        client: Any = None,
        allowed_tools: Optional[list[str]] = None,
        cache: Optional[ToolCache] = None,
        event_log_path: Optional[PathLike] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        extra_request_params: Optional[dict[str, Any]] = None,
        approval_manager: Optional[ApprovalManager] = None,
        context_optimizer: Optional[ContextOptimizer] = None,
        router: Optional[ModelRouter] = None,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        llm_max_retries: int = DEFAULT_LLM_MAX_RETRIES,
        llm_backoff_base_seconds: float = DEFAULT_LLM_BACKOFF_BASE_SECONDS,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Build an agent.

        Args:
            config: Name, model, prompt, ceilings, and gated tool names.
            tool_registry: Tools available to this agent.
            client: An Anthropic client. Constructed on first use when
                omitted, so importing this module never needs credentials.
            allowed_tools: Tool allowlist. ``None`` permits every registered
                tool.
            cache: Tool result cache. A fresh one is created when omitted;
                pass ``ToolCache(default_ttl_seconds=0)`` to disable reuse.
            event_log_path: JSONL file to record runs to. Recording is what
                makes a run replayable later.
            max_tokens: Output ceiling per model call.
            max_iterations: Hard ceiling on model calls in one run, enforced
                even when every budget ceiling is ``None``. A backstop
                against an unbounded loop, not a substitute for a budget —
                raise it for genuinely long-running agents.
            extra_request_params: Merged into every request — the place to
                opt into ``thinking``, ``output_config``, and similar,
                which the framework deliberately does not impose.
            approval_manager: Records paused tool calls so a human can find
                and resolve them. When omitted, a pause is still logged as
                an event; it just is not enqueued anywhere.
            context_optimizer: Compresses oversized tool-result text before
                it is appended to the conversation sent to the model, and
                logs before/after token metrics. Omitted (the default)
                means every tool result goes to the model untouched — this
                is a per-run, constructor-level toggle, never a hardcoded
                behavior.
            router: Chooses which provider/model handles each model call,
                enforcing enabled/disabled providers and non-US-hosted
                opt-in gates. Omitted (the default) means this agent talks
                directly to its own ``client`` exactly as it would with no
                router at all — ``config.model`` decides the model, and
                ``config.model_override`` is ignored. With a router set,
                ``config.model`` is not consulted; the router's own
                default (or ``config.model_override``, to force a specific
                model for this run) decides instead.
            time_fn: Monotonic clock, injectable for tests.
            sleep_fn: Sleep used for tool and model-call retry backoff,
                injectable for tests.
            llm_max_retries: Retries after a model call's first attempt,
                for a failure judged transient (rate limits, 5xx server
                errors, connection/timeout errors) — the same category
                `SafeToolExecutor` already retries tool calls for, applied
                to the model call itself. A misconfiguration (bad request,
                missing credentials, a router refusal) is never retried,
                since retrying it would only fail the same way, more
                slowly. Each retry is logged as `LLM_CALL_RETRY` before
                sleeping `llm_backoff_base_seconds * 2**attempt`. Never
                consulted during replay — a replayed run serves recorded
                responses and has nothing transient to retry.
            llm_backoff_base_seconds: First backoff delay for a retried
                model call; each further retry doubles it.
            stream_callback: When set, called with each text delta as it
                arrives, for a live-typing UI (`agentmeshai.chat_mode`'s
                CLI is the intended caller). Applies only to the direct,
                non-routed Anthropic path — a configured `router` or an
                active `replay_from` never streams regardless of this
                setting, since neither `ProviderAdapter.call` nor
                `ReplayLog` has a streaming counterpart. Either way the
                call still logs and returns the same normalized response
                dict once it completes; nothing about logging, cost,
                retry, or replay differs from a non-streaming call.
        """
        self.config = config
        self.registry = tool_registry
        self.cache = cache if cache is not None else ToolCache()
        self.event_log_path = event_log_path
        self.max_tokens = max_tokens
        self.max_iterations = max_iterations
        self.extra_request_params = dict(extra_request_params or {})

        self.budget_guard = BudgetGuard(
            max_cost_usd=config.max_cost_usd,
            max_steps=config.max_steps,
            max_wall_clock_seconds=config.max_wall_clock_seconds,
        )
        self.permission_guard = PermissionGuard(allowed_tools)
        self.executor = SafeToolExecutor(
            config.requires_approval_for, sleep_fn=sleep_fn
        )
        self.approval_manager = approval_manager
        self.context_optimizer = context_optimizer
        self.router = router
        self.llm_max_retries = llm_max_retries
        self.llm_backoff_base_seconds = llm_backoff_base_seconds
        self.stream_callback = stream_callback

        self._client = client
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn

    # -- client ------------------------------------------------------------

    @property
    def client(self) -> Any:
        """The Anthropic client, constructed on first access if needed."""
        if self._client is None:
            import anthropic  # imported lazily: no credentials needed to import

            self._client = anthropic.Anthropic()
        return self._client

    # -- public API --------------------------------------------------------

    def run(
        self,
        goal: str,
        run_id: Optional[str] = None,
        *,
        replay_from: Optional[PathLike] = None,
        event_log: Optional[EventLog] = None,
    ) -> RunState:
        """Run the agent until it answers, is halted, or needs approval.

        Args:
            goal: What the agent should accomplish.
            run_id: Id for this run. Generated when omitted.
            replay_from: A JSONL recording to replay instead of making real
                calls. Model and tool responses are served from the
                recording, so the run reproduces without touching the
                network.
            event_log: Log to record into. Supply a shared one to record
                several agents into a single replayable log, as the
                orchestrator does; otherwise one is created per run.

        Returns:
            The final :class:`~agentmeshai.models.RunState`. A run halted by
            a guard comes back as a well-formed state — ``BUDGET_EXCEEDED``,
            ``FAILED``, or ``WAITING_APPROVAL`` — rather than an exception.

        Raises:
            ReplayDivergenceError: If a replay makes a recorded call more
                often than the recording holds it.
            ReplayMismatchError: If a replay makes a call the recording
                never held. Both propagate deliberately — a diverged replay
                is not a run outcome, it is a broken premise.
        """
        state = RunState(
            goal=goal,
            status=RunStatus.RUNNING,
            run_id=run_id or str(uuid.uuid4()),
        )
        replay = ReplayLog(replay_from) if replay_from is not None else None
        # The replay log is an oracle, not this run's log: a replayed run
        # records its own events so the event sequence matches the original.
        log = event_log if event_log is not None else EventLog(
            path=None if replay is not None else self.event_log_path,
            run_id=state.run_id,
        )
        started = self._time_fn()

        self._log(log, EventType.AGENT_START, {"goal": goal}, run_id=state.run_id)

        try:
            self._loop(goal, state, log, replay, started)
        except (ReplayDivergenceError, ReplayMismatchError):
            # Ordered before the generic handler on purpose: a diverged
            # replay must surface to the caller, never be recorded as an
            # ordinary agent failure and swallowed.
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as AGENT_ERROR
            self._log(
                log,
                EventType.AGENT_ERROR,
                {"error": f"{type(exc).__name__}: {exc}"},
                run_id=state.run_id,
            )
            state.status = RunStatus.FAILED

        return self._finalize(state, log)

    # -- the loop ----------------------------------------------------------

    def _loop(
        self,
        goal: str,
        state: RunState,
        log: EventLog,
        replay: Optional[ReplayLog],
        started: float,
    ) -> None:
        """Drive a fresh conversation until the run reaches a terminal state."""
        self._run_loop(
            state,
            log,
            replay,
            started,
            messages=[{"role": "user", "content": goal}],
            step=0,
        )

    def _run_loop(
        self,
        state: RunState,
        log: EventLog,
        replay: Optional[ReplayLog],
        started: float,
        *,
        messages: list[dict[str, Any]],
        step: int,
        cancel_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        """Call the model and resolve tools until the run terminates.

        Args:
            cancel_check: Consulted once per iteration, before the next
                model call — never mid-flight of one already in progress,
                so a tool call that has started (an `apply_patch`, a
                `run_command`) always finishes rather than being cut off
                partway through. Returning a non-``None`` string means
                "stop now, this is what should happen next": the run
                halts with `status=RunStatus.INTERRUPTED` and
                `pending_message` set to that string, rather than
                continuing to the next step. Only ``run_turn``/
                ``resume_turn`` ever pass one — see
                `agentmeshai.chat_mode.ChatSession.send`; `run`/`resume`
                never do, so task/scan/fix mode and `Orchestrator` never
                produce this status.
        """
        tools = self.registry.to_anthropic_tools()

        while True:
            if cancel_check is not None:
                pending_message = cancel_check()
                if pending_message is not None:
                    self._log(
                        log,
                        EventType.INTERRUPTED,
                        {"steps": step, "pending_message": pending_message},
                        run_id=state.run_id,
                    )
                    state.status = RunStatus.INTERRUPTED
                    state.pending_message = pending_message
                    return

            if step >= self.max_iterations:
                # Structural backstop, checked before the budget so an
                # all-unlimited config still terminates.
                err = BudgetExceededError(
                    "iterations",
                    self.max_iterations,
                    step,
                    current_cost_usd=state.total_cost_usd,
                    current_steps=step,
                    elapsed_seconds=self._time_fn() - started,
                )
                self._log(
                    log, err.event_type, err.to_payload(), run_id=state.run_id
                )
                state.status = RunStatus.BUDGET_EXCEEDED
                return

            try:
                # This run's own spend, not the log's: a shared
                # orchestration log also holds every other node's cost, and
                # charging that against one agent's ceiling would halt it
                # for work it never did. The orchestrator's global guard is
                # what watches the total.
                self.budget_guard.check(
                    state.total_cost_usd, step, self._time_fn() - started
                )
            except BudgetExceededError as err:
                # The guard's payload is already event-shaped; log it as-is.
                self._log(
                    log, err.event_type, err.to_payload(), run_id=state.run_id
                )
                state.status = RunStatus.BUDGET_EXCEEDED
                return

            response = self._call_model(messages, tools, log, replay, state)
            step += 1

            if response.get("stop_reason") == "refusal":
                # Distinct from a normal completion: the model declined
                # rather than answering, so reporting COMPLETE with
                # whatever (possibly empty) text came back would tell a
                # caller checking .status the run succeeded when it did
                # not. No final_answer is set, matching every other
                # non-completing halt (BUDGET_EXCEEDED, permission denial).
                self._log(
                    log,
                    EventType.MODEL_REFUSED,
                    {
                        "steps": step,
                        "stop_details": response.get("stop_details"),
                    },
                    run_id=state.run_id,
                )
                state.status = RunStatus.FAILED
                return

            if response.get("stop_reason") != "tool_use":
                state.final_answer = _text_of(response)
                self._log(
                    log,
                    EventType.AGENT_COMPLETE,
                    {"final_answer": state.final_answer, "steps": step},
                    run_id=state.run_id,
                )
                state.status = RunStatus.COMPLETE
                return

            messages.append({"role": "assistant", "content": response["content"]})

            tool_results = self._process_blocks(
                response["content"], state, log, replay
            )
            if tool_results is None:
                return  # halted: permission denied or awaiting approval

            messages.append({"role": "user", "content": tool_results})

    def _process_blocks(
        self,
        blocks: list[dict[str, Any]],
        state: RunState,
        log: EventLog,
        replay: Optional[ReplayLog],
    ) -> Optional[list[dict[str, Any]]]:
        """Resolve every tool_use block in one assistant turn.

        Returns:
            The ``tool_result`` blocks to send back, or ``None`` if the run
            halted partway through.
        """
        results: list[dict[str, Any]] = []
        for block in blocks:
            if block.get("type") != "tool_use":
                continue
            outcome = self._handle_tool_use(block, state, log, replay)
            if outcome is None:
                return None
            results.append(outcome)
        return results

    def _handle_tool_use(
        self,
        block: dict[str, Any],
        state: RunState,
        log: EventLog,
        replay: Optional[ReplayLog],
    ) -> Optional[dict[str, Any]]:
        """Resolve one tool_use block.

        Returns:
            A ``tool_result`` content block to send back to the model, or
            ``None`` if the run must stop here.
        """
        name = block.get("name", "")
        params = block.get("input") or {}

        try:
            self.permission_guard.check(name)
        except PermissionDeniedError as err:
            self._log(
                log, err.event_type, err.to_payload(), run_id=state.run_id
            )
            state.status = RunStatus.FAILED
            return None

        call_event = self._log(
            log,
            EventType.TOOL_CALL,
            {"tool_name": name, "params": params, "tool_use_id": block.get("id")},
            run_id=state.run_id,
        )

        result = self._resolve_tool(name, params, replay)

        if requires_approval(result):
            # Same convention as the executor: one definition of "needs a
            # human", carried across module boundaries by the ToolResult.
            err = ApprovalRequiredError.from_result(result, params)
            approval_event = self._log(
                log,
                err.event_type,
                err.to_payload(),
                run_id=state.run_id,
                parent=call_event,
            )
            if self.approval_manager is not None:
                self.approval_manager.request(
                    state.run_id,
                    approval_event.id,
                    name,
                    params,
                    agent_name=self.config.name,
                )
            state.status = RunStatus.WAITING_APPROVAL
            return None

        self._log_tool_result(
            log, name, params, result, block, call_event, state.run_id
        )

        outcome = _tool_result_block(block.get("id"), result)
        return self._compress_outcome(outcome, name, log, replay, state.run_id)

    def _compress_outcome(
        self,
        outcome: dict[str, Any],
        tool_name: str,
        log: EventLog,
        replay: Optional[ReplayLog],
        run_id: str,
    ) -> dict[str, Any]:
        """Run a tool_result block's content through the context optimizer.

        A no-op — returning ``outcome`` unchanged — when this agent was
        built without a :attr:`context_optimizer`, or when ``content``
        isn't text at all (an `image` content block, from `read_image` —
        see `_render_tool_result_content`): the optimizer classifies and
        compresses text, and there is nothing to compress in an image's
        token cost, which the API itself determines from pixel
        dimensions, not content length. The raw, uncompressed result was
        already logged by :meth:`_log_tool_result` before this runs, so
        what replay serves back for ``TOOL_RESULT`` is unaffected either
        way; only what gets appended to the model-facing conversation
        changes here.
        """
        if self.context_optimizer is None or not isinstance(outcome["content"], str):
            return outcome
        outcome["content"] = self.context_optimizer.compress(
            tool_name=tool_name,
            text=outcome["content"],
            log=log,
            replay=replay,
            run_id=run_id,
        )
        return outcome

    def _log_tool_result(
        self,
        log: EventLog,
        name: str,
        params: dict[str, Any],
        result: ToolResult,
        block: dict[str, Any],
        call_event: Optional[Event],
        run_id: str,
    ) -> Event:
        """Record a resolved tool call.

        The ``tool_use_id`` is part of the payload so a paused run's
        conversation can be rebuilt from the log alone — a tool result is
        meaningless to the model without the call it answers.
        """
        return self._log(
            log,
            EventType.TOOL_RESULT,
            {
                "tool_name": name,
                "tool_use_id": block.get("id"),
                "input_hash": _tool_hash(name, params),
                "response": {"result": result.result, "error": result.error},
                "latency_ms": result.latency_ms,
            },
            run_id=run_id,
            parent=call_event,
        )

    # -- model calls -------------------------------------------------------

    def _call_model(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        log: EventLog,
        replay: Optional[ReplayLog],
        state: RunState,
    ) -> dict[str, Any]:
        """Issue one model call — or serve it from the recording — and log it."""
        request_messages = messages
        request_system = self.config.system_prompt
        if self.context_optimizer is not None:
            # Pure, deterministic functions of the current message list —
            # unlike tool-result compression, there is nothing here that
            # needs recording for replay: given the same messages, they
            # place the same breakpoints whether live or replayed.
            request_messages = place_cache_control(messages)
            request_system = place_system_cache_control(request_system)

        # With a router configured, config.model is not consulted at all —
        # the router's own default (or this run's model_override) decides,
        # so routing can be turned on for an agent without touching its
        # AgentConfig. Without one, model is exactly what it always was.
        effective_model = (
            self.router.resolve_model(self.config.model_override)
            if self.router is not None
            else self.config.model
        )

        request: dict[str, Any] = {
            "model": effective_model,
            "max_tokens": self.max_tokens,
            "system": request_system,
            "messages": request_messages,
        }
        if tools:
            request["tools"] = tools
        request.update(self.extra_request_params)

        input_hash = hash_input(request)
        # Logged before the call so a crash mid-flight still leaves a trace.
        # It carries no `input_hash` key: only the outcome event below is
        # indexed for replay, so each logical call has exactly one recorded
        # response and exhaustion counting stays honest.
        request_event = self._log(
            log,
            EventType.LLM_CALL,
            {
                "phase": "request",
                "model": effective_model,
                "request_hash": input_hash,
                "message_count": len(messages),
            },
            run_id=state.run_id,
        )

        if replay is not None:
            # Replay never touches a router either: the recorded response
            # is served back as-is, regardless of which provider or model
            # originally produced it. Nothing here is transient, so it
            # never goes through _call_with_retry.
            response = replay.get_recorded_response(
                EventType.LLM_CALL, input_hash
            )
        elif self.router is not None:
            response = self._call_with_retry(
                lambda: self.router.call(
                    model=effective_model,
                    max_tokens=self.max_tokens,
                    system=request_system,
                    messages=request_messages,
                    tools=tools if tools else None,
                    run_id=state.run_id,
                    extra=self.extra_request_params,
                ),
                log,
                state.run_id,
            )
        else:
            response = self._call_with_retry(
                lambda: self._issue_direct_call(request), log, state.run_id
            )

        usage = response.get("usage") or {}
        response_event = self._log(
            log,
            EventType.LLM_CALL,
            {
                "phase": "response",
                "model": effective_model,
                "input_hash": input_hash,
                "response": response,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "stop_reason": response.get("stop_reason"),
            },
            run_id=state.run_id,
            parent=request_event,
        )
        # Accumulated per run so the agent's own ceiling is measured against
        # its own spend even when the log is shared.
        state.total_cost_usd += response_event.payload.get("cost_usd", 0.0)
        return response

    def _call_with_retry(
        self,
        make_call: Callable[[], dict[str, Any]],
        log: EventLog,
        run_id: str,
    ) -> dict[str, Any]:
        """Issue a model call, retrying a transient failure with backoff.

        Only a failure :func:`_is_retryable_llm_error` judges transient is
        retried; anything else — a bad request, missing credentials, a
        router refusal like ``ProviderOptInRequiredError`` — propagates on
        the first attempt, exactly as it would with no retry logic at all.
        Exhausting every retry also propagates, to be caught by the same
        outer handler that turns any other unexpected exception into
        ``AGENT_ERROR`` / ``FAILED``.
        """
        attempts = max(0, self.llm_max_retries) + 1
        for attempt in range(attempts):
            try:
                return make_call()
            except Exception as exc:  # noqa: BLE001 - re-raised below when it should be
                if attempt == attempts - 1 or not _is_retryable_llm_error(exc):
                    raise
                delay = self.llm_backoff_base_seconds * (2**attempt)
                self._log(
                    log,
                    EventType.LLM_CALL_RETRY,
                    {
                        "attempt": attempt + 1,
                        "max_attempts": attempts,
                        "error": f"{type(exc).__name__}: {exc}",
                        "delay_seconds": delay,
                    },
                    run_id=run_id,
                )
                self._sleep_fn(delay)
        raise AssertionError(  # pragma: no cover - loop always returns or raises
            "unreachable: _call_with_retry's loop must return or raise"
        )

    def _issue_direct_call(self, request: dict[str, Any]) -> dict[str, Any]:
        """Issue one call via the direct (non-routed) Anthropic client.

        Streams token-by-token through :attr:`stream_callback` when one is
        configured; otherwise issues a plain, non-streaming call exactly
        as before streaming existed. Either way this returns the same
        normalized response dict — nothing downstream (logging, cost,
        retry, replay) can tell a streamed call from a non-streaming one.
        """
        if self.stream_callback is None:
            return normalize_anthropic_response(self.client.messages.create(**request))

        with self.client.messages.stream(**request) as stream:
            for text in stream.text_stream:
                self.stream_callback(text)
            return normalize_anthropic_response(stream.get_final_message())

    # -- tools -------------------------------------------------------------

    def _resolve_tool(
        self,
        name: str,
        params: dict[str, Any],
        replay: Optional[ReplayLog],
    ) -> ToolResult:
        """Produce a tool result from the recording, the cache, or the tool."""
        if replay is not None:
            recorded = replay.get_recorded_response(
                EventType.TOOL_RESULT, _tool_hash(name, params)
            )
            return ToolResult(
                tool_name=name,
                result=recorded.get("result"),
                error=recorded.get("error"),
                latency_ms=0.0,
            )

        gated = name in self.executor.requires_confirmation
        # The cache must never answer for a gated tool, or an earlier
        # approved call would silently authorize a later one.
        if not gated and self.cache.has(name, params):
            return ToolResult(
                tool_name=name,
                result=self.cache.get(name, params),
                error=None,
                latency_ms=0.0,
            )

        try:
            func = self.registry.get(name)
        except ToolNotFoundError as exc:
            return ToolResult(
                tool_name=name, result=None, error=str(exc), latency_ms=0.0
            )

        result = self.executor.execute(func, params, tool_name=name)
        if not gated and result.error is None:
            self.cache.set(name, params, result.result)
        return result

    # -- resume ------------------------------------------------------------

    def resume(
        self,
        run_state: RunState,
        approved: bool,
        *,
        resolver_note: str = "",
        approval_manager: Optional[ApprovalManager] = None,
        event_log: Optional[EventLog] = None,
    ) -> RunState:
        """Continue a run that paused for approval.

        The conversation is rebuilt from ``run_state.events`` rather than
        held in memory between calls, so a run can be resumed by a
        different process than the one that paused it — including one that
        loaded the run back from its JSONL recording.

        Args:
            run_state: The paused state returned by :meth:`run`.
            approved: Whether the human approved the gated call.
            resolver_note: Why, recorded on the decision event.
            approval_manager: Manager holding the pending request. Defaults
                to the agent's own. The request is marked resolved when one
                is found; a decision is recorded either way.
            event_log: Log to continue writing into. Supply the shared log a
                paused orchestration already wrote to; otherwise one is
                seeded from the run's own events.

        Returns:
            The continued run's final state.

        Raises:
            ValueError: If the run is not waiting on an approval.
        """
        if run_state.status is not RunStatus.WAITING_APPROVAL:
            raise ValueError(
                f"Run {run_state.run_id!r} is {run_state.status.value}, not "
                f"WAITING_APPROVAL — there is nothing to resume."
            )

        resumed = RunState(
            goal=run_state.goal,
            status=RunStatus.RUNNING,
            run_id=run_state.run_id,
            total_cost_usd=run_state.total_cost_usd,
            final_answer=run_state.final_answer,
        )
        # A supplied log already holds this run's history, so seeding it
        # again would duplicate every event.
        log = (
            event_log if event_log is not None else self._seeded_log(run_state)
        )
        started = self._time_fn()

        context = self._reconstruct(run_state)
        self._record_decision(
            context, approved, resolver_note, log, approval_manager
        )

        outcome = self._resolve_gated_call(
            context.gated_block, approved, resolver_note, log, resumed.run_id
        )
        results = context.prior_results + [outcome]

        remaining = self._process_blocks(
            context.remaining_blocks, resumed, log, None
        )
        if remaining is None:
            return self._finalize(resumed, log)  # paused or halted again
        results.extend(remaining)

        messages = context.messages + [{"role": "user", "content": results}]

        try:
            self._run_loop(
                resumed, log, None, started, messages=messages, step=context.step
            )
        except (ReplayDivergenceError, ReplayMismatchError):
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as AGENT_ERROR
            self._log(
                log,
                EventType.AGENT_ERROR,
                {"error": f"{type(exc).__name__}: {exc}"},
                run_id=resumed.run_id,
            )
            resumed.status = RunStatus.FAILED

        return self._finalize(resumed, log)

    # -- persistent sessions (chat mode) ------------------------------------

    def run_turn(
        self,
        messages: list[dict[str, Any]],
        user_message: str,
        *,
        run_id: Optional[str] = None,
        event_log: Optional[EventLog] = None,
        cancel_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> RunState:
        """Continue an existing conversation with one new user turn.

        Unlike :meth:`run`, which always starts a fresh conversation from
        a single goal, this appends ``user_message`` to ``messages`` and
        continues the loop from there — mutating the list in place, so
        the caller's own reference reflects this turn's whole exchange
        (assistant replies, any tool_use/tool_result pairs) once this
        returns. Built for a persistent session
        (:class:`~agentmeshai.chat_mode.ChatSession`) where later turns
        aren't known in advance — there is deliberately no ``replay_from``
        here, for exactly that reason: a chat session's whole point is
        that it isn't a fixed, reproducible script.

        Args:
            messages: The conversation so far. Mutated in place.
            user_message: What the user said this turn.
            run_id: Id for this turn specifically — a fresh run per turn,
                not one id reused for the whole session. Generated when
                omitted. A session's cumulative budget/cost is the
                caller's responsibility to track across turns; see
                ``ChatSession``.
            event_log: Log to record into. Supply the session's shared
                log to keep every turn's events in one place.
            cancel_check: Consulted before every step this turn takes —
                see `_run_loop`'s own docstring for exactly when and how.
                Omit (the default) for a turn that can't be interrupted
                mid-flight, exactly as before this parameter existed.

        Returns:
            This turn's final state. If it pauses for approval
            (``RunStatus.WAITING_APPROVAL``), resolve it with
            :meth:`resume_turn` — passing this same ``messages`` list —
            not :meth:`resume`, which reconstructs a single turn's
            conversation from recorded events and would discard every
            earlier turn's history a chat session depends on. If it is
            interrupted (``RunStatus.INTERRUPTED``), `pending_message`
            carries what should become the next turn — this call does
            not start it itself.
        """
        messages.append({"role": "user", "content": user_message})
        state = RunState(
            goal=user_message,
            status=RunStatus.RUNNING,
            run_id=run_id or str(uuid.uuid4()),
        )
        log = event_log if event_log is not None else EventLog(
            path=self.event_log_path, run_id=state.run_id
        )
        started = self._time_fn()

        self._log(log, EventType.AGENT_START, {"goal": user_message}, run_id=state.run_id)

        try:
            self._run_loop(
                state, log, None, started, messages=messages, step=0,
                cancel_check=cancel_check,
            )
        except (ReplayDivergenceError, ReplayMismatchError):
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as AGENT_ERROR
            self._log(
                log,
                EventType.AGENT_ERROR,
                {"error": f"{type(exc).__name__}: {exc}"},
                run_id=state.run_id,
            )
            state.status = RunStatus.FAILED

        return self._finalize(state, log)

    def resume_turn(
        self,
        messages: list[dict[str, Any]],
        run_state: RunState,
        approved: bool,
        *,
        resolver_note: str = "",
        event_log: Optional[EventLog] = None,
        cancel_check: Optional[Callable[[], Optional[str]]] = None,
    ) -> RunState:
        """Continue a chat turn that paused for approval.

        The live-conversation counterpart to :meth:`resume`: rather than
        rebuilding the conversation from ``run_state.events`` (which would
        reconstruct only this one turn, discarding every earlier turn a
        persistent session already holds in memory), this continues
        directly from ``messages`` — the same list :meth:`run_turn` was
        given for this turn, expected to still end in the assistant turn
        containing the gated call, with nothing appended after it yet.
        Mutated in place, exactly like :meth:`run_turn`.

        Args:
            messages: This turn's live conversation, as left by the
                :meth:`run_turn` call that paused. Mutated in place.
            run_state: The paused state :meth:`run_turn` returned.
            approved: Whether the human approved the gated call.
            resolver_note: Why, recorded on the decision event.
            event_log: Log to continue writing into — pass the same log
                ``run_turn`` used.
            cancel_check: See `run_turn` — consulted for every step this
                resumed turn takes after the gated call is resolved.

        Returns:
            The continued turn's final state.

        Raises:
            ValueError: If the run is not waiting on an approval, or its
                gated call cannot be located in ``messages`` (i.e.
                ``messages`` is not the list this turn actually paused on).
        """
        if run_state.status is not RunStatus.WAITING_APPROVAL:
            raise ValueError(
                f"Run {run_state.run_id!r} is {run_state.status.value}, not "
                f"WAITING_APPROVAL — there is nothing to resume."
            )

        events = sorted(run_state.events, key=lambda event: event.seq or 0)
        approval = next(
            (
                event
                for event in reversed(events)
                if event.type is EventType.APPROVAL_REQUESTED
            ),
            None,
        )
        if approval is None:
            raise ValueError(
                f"Run {run_state.run_id!r} has no APPROVAL_REQUESTED event "
                f"to resume from."
            )
        by_id = {event.id: event for event in events}
        call_event = by_id.get(approval.parent_event_id or "")
        if call_event is None:
            raise ValueError(
                f"The approval event in run {run_state.run_id!r} has no "
                f"originating TOOL_CALL event to identify the gated call."
            )
        gated_id = call_event.payload.get("tool_use_id")

        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError(
                "messages does not end in the assistant turn this run "
                "paused on — pass the same list run_turn was given."
            )
        tool_uses = [
            block
            for block in messages[-1].get("content") or []
            if block.get("type") == "tool_use"
        ]
        index = next(
            (
                position
                for position, block in enumerate(tool_uses)
                if block.get("id") == gated_id
            ),
            None,
        )
        if index is None:
            raise ValueError(
                f"The gated tool call {gated_id!r} is not present in "
                f"messages' last (assistant) turn."
            )

        # How many model calls this turn already made, so the resumed loop's
        # step/iteration ceiling picks up where this turn paused rather than
        # resetting — the same count resume()'s own reconstruction tracks.
        step = sum(
            1
            for event in events
            if event.type is EventType.LLM_CALL
            and event.payload.get("phase") == "response"
        )

        resumed = RunState(
            goal=run_state.goal,
            status=RunStatus.RUNNING,
            run_id=run_state.run_id,
            total_cost_usd=run_state.total_cost_usd,
            final_answer=run_state.final_answer,
        )
        log = event_log if event_log is not None else self._seeded_log(run_state)
        started = self._time_fn()

        self._log(
            log,
            EventType.APPROVAL_GRANTED if approved else EventType.APPROVAL_DENIED,
            {
                "run_id": run_state.run_id,
                "approval_event_id": approval.id,
                "tool_name": call_event.payload.get("tool_name"),
                "params": call_event.payload.get("params") or {},
                "approved": approved,
                "resolver_note": resolver_note,
            },
            run_id=run_state.run_id,
        )

        # This turn's already-resolved-but-not-yet-appended results (any
        # tool_use blocks before the gated one in the *same* assistant
        # turn) live only in the event log at this point — _process_blocks
        # discarded its in-memory results when it halted on the gate, the
        # same reason resume()'s own reconstruction has to recover them
        # from TOOL_RESULT events rather than an in-memory list. Scoped to
        # events after this gated turn's own LLM_CALL response — a chat
        # session's earlier turns already have their tool_results sitting
        # correctly in `messages`, and re-including them here would
        # duplicate them under a turn that never asked for them.
        gated_turn_seq = 0
        for event in events:
            if event.type is not EventType.LLM_CALL or event.payload.get("phase") != "response":
                continue
            content = (event.payload.get("response") or {}).get("content") or []
            if gated_id in {b.get("id") for b in content if b.get("type") == "tool_use"}:
                gated_turn_seq = event.seq or 0
                break

        prior_results = [
            {
                "type": "tool_result",
                "tool_use_id": event.payload.get("tool_use_id"),
                "content": _render_tool_result_content(
                    (event.payload.get("response") or {}).get("error")
                    or (event.payload.get("response") or {}).get("result")
                ),
                "is_error": bool((event.payload.get("response") or {}).get("error")),
            }
            for event in events
            if event.type is EventType.TOOL_RESULT and (event.seq or 0) > gated_turn_seq
        ]

        outcome = self._resolve_gated_call(
            tool_uses[index], approved, resolver_note, log, resumed.run_id
        )
        results = prior_results + [outcome]

        remaining = self._process_blocks(tool_uses[index + 1 :], resumed, log, None)
        if remaining is None:
            return self._finalize(resumed, log)  # paused or halted again
        results.extend(remaining)

        messages.append({"role": "user", "content": results})

        try:
            self._run_loop(
                resumed, log, None, started, messages=messages, step=step,
                cancel_check=cancel_check,
            )
        except (ReplayDivergenceError, ReplayMismatchError):
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as AGENT_ERROR
            self._log(
                log,
                EventType.AGENT_ERROR,
                {"error": f"{type(exc).__name__}: {exc}"},
                run_id=resumed.run_id,
            )
            resumed.status = RunStatus.FAILED

        return self._finalize(resumed, log)

    def _record_decision(
        self,
        context: "_ResumeContext",
        approved: bool,
        resolver_note: str,
        log: EventLog,
        approval_manager: Optional[ApprovalManager],
    ) -> None:
        """Log APPROVAL_GRANTED or APPROVAL_DENIED for the paused call."""
        manager = (
            approval_manager
            if approval_manager is not None
            else self.approval_manager
        )
        pending = (
            manager.get(context.run_id, context.approval_event_id)
            if manager is not None
            else None
        )

        if manager is not None and pending is not None and pending.is_pending:
            manager.resolve(
                context.run_id,
                context.approval_event_id,
                approved,
                resolver_note,
                log=log,
            )
            return

        # No manager tracking this pause: record the decision anyway, so the
        # event log stays a complete account of the run either way.
        self._log(
            log,
            (
                EventType.APPROVAL_GRANTED
                if approved
                else EventType.APPROVAL_DENIED
            ),
            {
                "run_id": context.run_id,
                "approval_event_id": context.approval_event_id,
                "tool_name": context.gated_block.get("name"),
                "params": context.gated_block.get("input") or {},
                "approved": approved,
                "resolver_note": resolver_note,
            },
            run_id=context.run_id,
        )

    def _execute_approved(
        self, tool_name: str, params: dict[str, Any]
    ) -> ToolResult:
        """Run a tool whose gate a human has just opened."""
        try:
            func = self.registry.get(tool_name)
        except ToolNotFoundError as exc:
            return ToolResult(
                tool_name=tool_name, result=None, error=str(exc), latency_ms=0.0
            )

        # A one-off executor without this tool's gate: the standing executor
        # would refuse it again, which is exactly what it is meant to do.
        approved_executor = SafeToolExecutor(
            self.executor.requires_confirmation - {tool_name},
            sleep_fn=self._sleep_fn,
        )
        return approved_executor.execute(func, params, tool_name=tool_name)

    def _resolve_gated_call(
        self,
        block: dict[str, Any],
        approved: bool,
        resolver_note: str,
        log: EventLog,
        run_id: str,
    ) -> dict[str, Any]:
        """Execute or deny a gated tool_use block and return its tool_result.

        Shared by :meth:`resume` (reconstructs its conversation from a
        run's recorded events) and :meth:`resume_turn` (continues a live,
        in-memory conversation directly) — the decision, execution, and
        optional compression are identical either way; only where the
        surrounding conversation comes from differs.
        """
        tool_name = block.get("name", "")
        params = block.get("input") or {}

        if approved:
            result = self._execute_approved(tool_name, params)
        else:
            # Denial is fed back as a failed tool result rather than ending
            # the run, so the model can explain or route around it — and it
            # is logged like any other result. Without that event, a later
            # resume rebuilding the conversation from the log would find a
            # tool_use with no matching tool_result and build a request the
            # API rejects.
            result = ToolResult(
                tool_name=tool_name,
                result=None,
                error=_denial_message(tool_name, resolver_note),
                latency_ms=0.0,
            )

        self._log_tool_result(log, tool_name, params, result, block, None, run_id)
        outcome = _tool_result_block(block.get("id"), result)
        return self._compress_outcome(outcome, tool_name, log, None, run_id)

    def _seeded_log(self, run_state: RunState) -> EventLog:
        """Return a log carrying the paused run's history.

        Seeded with persistence off so replaying the history into it does
        not duplicate it on disk; the file is reattached afterwards, so
        only genuinely new events are appended to the recording.
        """
        log = EventLog(path=None, run_id=run_state.run_id)
        for event in run_state.events:
            log.append(event)
        log.path = Path(self.event_log_path) if self.event_log_path else None
        return log

    def _reconstruct(self, run_state: RunState) -> "_ResumeContext":
        """Rebuild the conversation as it stood when the run paused."""
        events = sorted(run_state.events, key=lambda event: event.seq or 0)

        approval = next(
            (
                event
                for event in reversed(events)
                if event.type is EventType.APPROVAL_REQUESTED
            ),
            None,
        )
        if approval is None:
            raise ValueError(
                f"Run {run_state.run_id!r} has no APPROVAL_REQUESTED event to "
                f"resume from."
            )

        by_id = {event.id: event for event in events}
        call_event = by_id.get(approval.parent_event_id or "")
        if call_event is None:
            raise ValueError(
                f"The approval event in run {run_state.run_id!r} has no "
                f"originating TOOL_CALL event to identify the gated call."
            )
        gated_id = call_event.payload.get("tool_use_id")

        messages: list[dict[str, Any]] = [
            {"role": "user", "content": run_state.goal}
        ]
        pending_results: list[dict[str, Any]] = []
        assistant_blocks: list[dict[str, Any]] = []
        step = 0

        for event in events:
            if (
                event.type is EventType.LLM_CALL
                and event.payload.get("phase") == "response"
            ):
                step += 1
                if pending_results:
                    messages.append(
                        {"role": "user", "content": pending_results}
                    )
                    pending_results = []
                response = event.payload.get("response") or {}
                if response.get("stop_reason") == "tool_use":
                    assistant_blocks = response.get("content") or []
                    messages.append(
                        {"role": "assistant", "content": assistant_blocks}
                    )
            elif event.type is EventType.TOOL_RESULT:
                pending_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": event.payload.get("tool_use_id"),
                        "content": _render_tool_result_content(
                            (event.payload.get("response") or {}).get("error")
                            or (event.payload.get("response") or {}).get("result")
                        ),
                        "is_error": bool(
                            (event.payload.get("response") or {}).get("error")
                        ),
                    }
                )

        tool_uses = [
            block for block in assistant_blocks if block.get("type") == "tool_use"
        ]
        index = next(
            (
                position
                for position, block in enumerate(tool_uses)
                if block.get("id") == gated_id
            ),
            None,
        )
        if index is None:
            raise ValueError(
                f"The gated tool call {gated_id!r} is not present in the "
                f"paused turn of run {run_state.run_id!r}."
            )

        return _ResumeContext(
            run_id=run_state.run_id,
            approval_event_id=approval.id,
            messages=messages,
            prior_results=pending_results,
            gated_block=tool_uses[index],
            remaining_blocks=tool_uses[index + 1 :],
            step=step,
        )

    # -- bookkeeping -------------------------------------------------------

    def _log(
        self,
        log: EventLog,
        event_type: EventType,
        payload: dict[str, Any],
        *,
        run_id: str,
        parent: Optional[Event] = None,
    ) -> Event:
        """Append an event for this run and return it.

        The run id is stamped explicitly rather than left to the log to
        fill in: an orchestrated run shares one log across nodes, and
        without this every node's events would inherit the orchestration's
        id and stop being attributable to the node that produced them.
        """
        event = Event(
            type=event_type,
            agent_name=self.config.name,
            payload=payload,
            parent_event_id=parent.id if parent is not None else None,
            run_id=run_id,
        )
        log.append(event)
        return event

    def _finalize(self, state: RunState, log: EventLog) -> RunState:
        """Copy this run's own events onto the run state.

        Scoped by run id, not the whole log: with a shared orchestration
        log, an unscoped copy would hand every node every other node's
        events. Cost is accumulated as the run goes, for the same reason.
        """
        state.events = log.get_events(state.run_id)
        return state

    def __repr__(self) -> str:
        return (
            f"Agent(name={self.config.name!r}, model={self.config.model!r}, "
            f"tools={self.registry.names()})"
        )


# --------------------------------------------------------------------------
# Response handling
# --------------------------------------------------------------------------

# Response normalization now lives in .router (normalize_anthropic_response,
# imported above): every provider adapter targets that same canonical
# shape, so it belongs where the other adapters do, not duplicated here.


def _is_retryable_llm_error(exc: BaseException) -> bool:
    """Report whether a model-call failure is worth retrying.

    Transient: rate limits, 5xx server errors, and connection/timeout
    errors — from the Anthropic SDK directly (the non-routed path) or from
    the router's `OpenAICompatibleAdapter`, which makes its HTTP call with
    the standard library rather than the SDK. A misconfiguration (a bad
    request, missing/invalid credentials, a router refusal such as
    `ProviderOptInRequiredError`) is never retried — retrying it would
    only fail the same way, `llm_max_retries` times slower.

    Anthropic's own `RetryableError` is an explicit opt-in marker some
    error paths raise specifically to request a retry; anything else is
    judged by status code, the same way the SDK's own built-in retry
    policy does.
    """
    try:
        import anthropic
    except ImportError:  # pragma: no cover - anthropic is a hard dependency
        anthropic = None

    if anthropic is not None:
        if isinstance(exc, (anthropic.APIConnectionError, anthropic.RetryableError)):
            return True
        if isinstance(exc, anthropic.APIStatusError):
            return exc.status_code == 429 or exc.status_code >= 500

    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or exc.code >= 500
    if isinstance(exc, urllib.error.URLError):
        return True

    return False


def _text_of(response: dict[str, Any]) -> str:
    """Join the text blocks of a normalized response."""
    return "".join(
        block.get("text", "")
        for block in response.get("content", [])
        if block.get("type") == "text"
    )


def _tool_hash(name: str, params: dict[str, Any]) -> str:
    """Return the replay key for a tool call."""
    return hash_input({"tool_name": name, "params": params})


def _tool_result_block(
    tool_use_id: Optional[str], result: ToolResult
) -> dict[str, Any]:
    """Render a tool result as the content block sent back to the model."""
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": _render_tool_result_content(
            result.error if result.error is not None else result.result
        ),
        "is_error": result.error is not None,
    }


def _is_image_result(value: Any) -> bool:
    """Whether ``value`` is `read_image`'s result shape — the one tool
    result in this repository that isn't text.

    A plain dict, not a dedicated type, so it round-trips through the
    event log and replay identically to any other tool result (see
    `agentmeshai.tools.image`'s own docstring) — recognized here purely
    by shape, the same way `agentmeshai.guardrails.requires_approval`
    recognizes a gated `ToolResult` by shape rather than a subclass.
    """
    return (
        isinstance(value, dict)
        and value.get("type") == "image"
        and isinstance(value.get("media_type"), str)
        and isinstance(value.get("data"), str)
    )


def _render_tool_result_content(value: Any) -> Union[str, list[dict[str, Any]]]:
    """Render a raw tool result/error value as the ``content`` a
    ``tool_result`` block sends back to the model.

    A plain string for everything except `read_image`'s result shape,
    which becomes a real ``image`` content block instead of stringified
    base64 JSON — every other tool in this repository returns text or
    JSON-serializable data, so this is the only value ever routed down
    the non-string branch.
    """
    if _is_image_result(value):
        return [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": value["media_type"],
                    "data": value["data"],
                },
            }
        ]
    return _stringify(value)


def _denial_message(tool_name: str, resolver_note: str) -> str:
    """Explain a refused tool call to the model in terms it can act on."""
    message = (
        f"The call to {tool_name!r} was denied by a human reviewer and was "
        f"not executed. Do not retry it. Continue using the tools you are "
        f"permitted to use, or explain why you cannot proceed without this "
        f"action."
    )
    if resolver_note:
        message += f" Reviewer's note: {resolver_note}"
    return message


@dataclass
class _ResumeContext:
    """The conversation as it stood when a run paused for approval."""

    run_id: str
    approval_event_id: str
    messages: list[dict[str, Any]]
    prior_results: list[dict[str, Any]] = field(default_factory=list)
    gated_block: dict[str, Any] = field(default_factory=dict)
    remaining_blocks: list[dict[str, Any]] = field(default_factory=list)
    step: int = 0


def _stringify(value: Any) -> str:
    """Render a tool result as the string the API expects."""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)
