"""Tests for budget, permission, and approval enforcement."""

import pytest

from agentmeshai.guardrails import (
    ApprovalRequiredError,
    BudgetExceededError,
    BudgetGuard,
    GuardrailError,
    PermissionDeniedError,
    PermissionGuard,
    raise_if_approval_required,
)
from agentmeshai.event_log import EventLog
from agentmeshai.models import Event, EventType, ToolResult
from agentmeshai.registry import (
    APPROVAL_REQUIRED,
    SafeToolExecutor,
    requires_approval,
)


# ---------------------------------------------------------------------------
# BudgetGuard — each limit individually
# ---------------------------------------------------------------------------


def test_cost_limit_raises_when_reached() -> None:
    guard = BudgetGuard(max_cost_usd=1.50)

    with pytest.raises(BudgetExceededError) as excinfo:
        guard.check(current_cost=1.50, current_steps=0, elapsed_seconds=0.0)

    assert excinfo.value.limit == "cost_usd"


def test_cost_limit_raises_when_passed() -> None:
    guard = BudgetGuard(max_cost_usd=1.50)

    with pytest.raises(BudgetExceededError):
        guard.check(current_cost=2.00, current_steps=0, elapsed_seconds=0.0)


def test_cost_limit_allows_when_under() -> None:
    BudgetGuard(max_cost_usd=1.50).check(1.49, 0, 0.0)


def test_step_limit_raises_when_reached() -> None:
    guard = BudgetGuard(max_steps=10)

    with pytest.raises(BudgetExceededError) as excinfo:
        guard.check(current_cost=0.0, current_steps=10, elapsed_seconds=0.0)

    assert excinfo.value.limit == "steps"


def test_step_limit_allows_when_under() -> None:
    BudgetGuard(max_steps=10).check(0.0, 9, 0.0)


def test_wall_clock_limit_raises_when_reached() -> None:
    guard = BudgetGuard(max_wall_clock_seconds=300.0)

    with pytest.raises(BudgetExceededError) as excinfo:
        guard.check(current_cost=0.0, current_steps=0, elapsed_seconds=300.0)

    assert excinfo.value.limit == "wall_clock_seconds"


def test_wall_clock_limit_allows_when_under() -> None:
    BudgetGuard(max_wall_clock_seconds=300.0).check(0.0, 0, 299.9)


# ---------------------------------------------------------------------------
# BudgetGuard — unlimited and combined
# ---------------------------------------------------------------------------


def test_all_limits_none_allows_everything() -> None:
    BudgetGuard().check(current_cost=1e9, current_steps=10**6, elapsed_seconds=1e9)


def test_unset_limits_do_not_constrain_their_dimension() -> None:
    guard = BudgetGuard(max_cost_usd=10.0)
    # Steps and time are unlimited, cost is well under.
    guard.check(current_cost=1.0, current_steps=10**6, elapsed_seconds=1e9)


def test_all_limits_set_and_all_under_is_allowed() -> None:
    guard = BudgetGuard(
        max_cost_usd=1.50, max_steps=10, max_wall_clock_seconds=300.0
    )
    guard.check(current_cost=1.49, current_steps=9, elapsed_seconds=299.0)


def test_check_defaults_to_a_fresh_run() -> None:
    BudgetGuard(max_cost_usd=1.0, max_steps=1, max_wall_clock_seconds=1.0).check()


@pytest.mark.parametrize(
    "cost, steps, elapsed, expected",
    [
        (5.0, 0, 0.0, "cost_usd"),
        (0.0, 99, 0.0, "steps"),
        (0.0, 0, 999.0, "wall_clock_seconds"),
    ],
)
def test_the_breached_limit_is_identified(
    cost: float, steps: int, elapsed: float, expected: str
) -> None:
    guard = BudgetGuard(
        max_cost_usd=1.50, max_steps=10, max_wall_clock_seconds=300.0
    )

    with pytest.raises(BudgetExceededError) as excinfo:
        guard.check(cost, steps, elapsed)

    assert excinfo.value.limit == expected


def test_multiple_breaches_report_the_first_in_check_order() -> None:
    guard = BudgetGuard(
        max_cost_usd=1.50, max_steps=10, max_wall_clock_seconds=300.0
    )

    with pytest.raises(BudgetExceededError) as excinfo:
        guard.check(current_cost=99.0, current_steps=99, elapsed_seconds=999.0)

    assert excinfo.value.limit == "cost_usd"
    assert BudgetGuard.CHECK_ORDER[0] == "cost_usd"


def test_zero_limits_stop_a_run_immediately() -> None:
    with pytest.raises(BudgetExceededError):
        BudgetGuard(max_steps=0).check(0.0, 0, 0.0)


# ---------------------------------------------------------------------------
# BudgetExceededError — structured detail
# ---------------------------------------------------------------------------


def test_budget_error_carries_structured_attributes() -> None:
    guard = BudgetGuard(max_cost_usd=1.50, max_steps=10)

    with pytest.raises(BudgetExceededError) as excinfo:
        guard.check(current_cost=2.25, current_steps=4, elapsed_seconds=12.5)

    error = excinfo.value
    assert error.limit == "cost_usd"
    assert error.limit_value == 1.50
    assert error.current_value == 2.25
    # The full run state at the breach, not only the breached dimension.
    assert error.current_cost_usd == 2.25
    assert error.current_steps == 4
    assert error.elapsed_seconds == 12.5


def test_budget_error_payload_is_event_ready() -> None:
    guard = BudgetGuard(max_steps=10)

    with pytest.raises(BudgetExceededError) as excinfo:
        guard.check(current_cost=0.5, current_steps=10, elapsed_seconds=3.0)

    payload = excinfo.value.to_payload()
    assert payload["limit"] == "steps"
    assert payload["limit_value"] == 10
    assert payload["current_value"] == 10
    assert payload["current_cost_usd"] == 0.5
    assert payload["elapsed_seconds"] == 3.0
    assert isinstance(payload["error"], str)
    assert excinfo.value.event_type is EventType.BUDGET_EXCEEDED


def test_budget_error_message_names_the_limit() -> None:
    with pytest.raises(BudgetExceededError, match="steps"):
        BudgetGuard(max_steps=3).check(0.0, 3, 0.0)


def test_budget_error_is_a_guardrail_error() -> None:
    with pytest.raises(GuardrailError):
        BudgetGuard(max_steps=1).check(0.0, 1, 0.0)


# ---------------------------------------------------------------------------
# PermissionGuard
# ---------------------------------------------------------------------------


def test_allowed_tool_passes() -> None:
    PermissionGuard(["search_web", "read_file"]).check("search_web")


def test_disallowed_tool_raises() -> None:
    guard = PermissionGuard(["search_web"])

    with pytest.raises(PermissionDeniedError) as excinfo:
        guard.check("delete_file")

    assert excinfo.value.tool_name == "delete_file"


def test_none_allows_every_tool() -> None:
    guard = PermissionGuard()

    guard.check("search_web")
    guard.check("delete_file")
    guard.check("anything_at_all")


def test_explicit_none_allows_every_tool() -> None:
    PermissionGuard(allowed_tools=None).check("delete_file")


def test_empty_allowlist_denies_everything() -> None:
    """An empty list is 'no tools', not 'no restriction' — it fails closed."""
    guard = PermissionGuard([])

    with pytest.raises(PermissionDeniedError):
        guard.check("search_web")


def test_permission_error_carries_structured_attributes() -> None:
    guard = PermissionGuard(["search_web", "read_file"])

    with pytest.raises(PermissionDeniedError) as excinfo:
        guard.check("send_email")

    error = excinfo.value
    assert error.tool_name == "send_email"
    assert error.allowed_tools == ["search_web", "read_file"]


def test_permission_error_payload_is_event_ready() -> None:
    guard = PermissionGuard(["search_web"])

    with pytest.raises(PermissionDeniedError) as excinfo:
        guard.check("send_email")

    payload = excinfo.value.to_payload()
    assert payload["tool_name"] == "send_email"
    assert payload["allowed_tools"] == ["search_web"]
    assert isinstance(payload["error"], str)


def test_permission_error_message_names_the_tool() -> None:
    with pytest.raises(PermissionDeniedError, match="send_email"):
        PermissionGuard(["search_web"]).check("send_email")


def test_permission_error_is_a_guardrail_error() -> None:
    with pytest.raises(GuardrailError):
        PermissionGuard([]).check("anything")


def test_permission_denial_has_its_own_event_type() -> None:
    """Denials are queryable as a category, not folded into generic errors."""
    with pytest.raises(PermissionDeniedError) as excinfo:
        PermissionGuard(["search_web"]).check("delete_file")

    assert excinfo.value.event_type is EventType.PERMISSION_DENIED
    assert excinfo.value.event_type is not EventType.AGENT_ERROR


def test_guardrail_event_types_are_distinct_from_each_other() -> None:
    event_types = {
        BudgetExceededError(
            "steps",
            1,
            1,
            current_cost_usd=0.0,
            current_steps=1,
            elapsed_seconds=0.0,
        ).event_type,
        PermissionDeniedError("delete_file", []).event_type,
        ApprovalRequiredError("send_email").event_type,
    }

    assert event_types == {
        EventType.BUDGET_EXCEEDED,
        EventType.PERMISSION_DENIED,
        EventType.APPROVAL_REQUESTED,
    }


# ---------------------------------------------------------------------------
# The Event contract agent.py depends on
# ---------------------------------------------------------------------------


def guardrail_errors() -> list[GuardrailError]:
    """One instance of each guardrail error, raised the way a run raises them."""
    errors: list[GuardrailError] = []

    try:
        BudgetGuard(max_cost_usd=1.0).check(2.0, 3, 4.0)
    except BudgetExceededError as exc:
        errors.append(exc)

    try:
        PermissionGuard(["search_web"]).check("delete_file")
    except PermissionDeniedError as exc:
        errors.append(exc)

    errors.append(
        ApprovalRequiredError("send_email", params={"to": "a@example.com"})
    )
    return errors


@pytest.mark.parametrize(
    "error", guardrail_errors(), ids=lambda e: type(e).__name__
)
def test_to_payload_is_directly_usable_as_an_event_payload(
    error: GuardrailError,
) -> None:
    """Event(type=err.event_type, payload=err.to_payload()) must just work.

    This is the contract agent.py relies on: a guard raises, the agent logs
    it with no transformation in between.
    """
    event = Event(
        type=error.event_type,
        agent_name="researcher",
        payload=error.to_payload(),
    )

    assert isinstance(event.type, EventType)
    assert event.type is error.event_type
    assert event.payload == error.to_payload()
    assert isinstance(event.payload, dict)


@pytest.mark.parametrize(
    "error", guardrail_errors(), ids=lambda e: type(e).__name__
)
def test_guardrail_events_survive_the_event_log_round_trip(
    error: GuardrailError, tmp_path
) -> None:
    """The payload must be JSON-safe, or persistence would fail at runtime."""
    path = tmp_path / "run.jsonl"
    log = EventLog(path, run_id="run-a")
    log.append(
        Event(
            type=error.event_type,
            agent_name="researcher",
            payload=error.to_payload(),
        )
    )

    reloaded = EventLog.from_jsonl(path)

    assert len(reloaded) == 1
    assert reloaded.get_events()[0].payload == error.to_payload()
    assert reloaded.get_events()[0].type is error.event_type


# ---------------------------------------------------------------------------
# ApprovalRequiredError — shared convention with registry.py
# ---------------------------------------------------------------------------


def send_email(to: str, subject: str) -> str:
    """A tool with a side effect, used to prove gating prevents execution."""
    raise AssertionError("gated tool must never execute")


def test_approval_error_carries_structured_attributes() -> None:
    error = ApprovalRequiredError("send_email", params={"to": "a@example.com"})

    assert error.tool_name == "send_email"
    assert error.params == {"to": "a@example.com"}
    assert error.result is None
    assert error.event_type is EventType.APPROVAL_REQUESTED


def test_approval_error_payload_is_event_ready() -> None:
    error = ApprovalRequiredError("send_email", params={"to": "a@example.com"})
    payload = error.to_payload()

    assert payload["tool_name"] == "send_email"
    assert payload["params"] == {"to": "a@example.com"}
    assert isinstance(payload["error"], str)


def test_approval_error_is_a_guardrail_error() -> None:
    assert isinstance(ApprovalRequiredError("send_email"), GuardrailError)


def test_executor_approval_result_becomes_an_approval_error() -> None:
    """The two modules speak one language, not two lookalike encodings.

    A result the registry's own predicate flags as needing approval must
    convert into an ApprovalRequiredError carrying the same tool name and
    the params that triggered it.
    """
    params = {"to": "a@example.com", "subject": "hello"}
    executor = SafeToolExecutor({"send_email"}, sleep_fn=lambda _: None)

    result = executor.execute(send_email, params)
    # registry.py's convention: a gated result, not an exception.
    assert requires_approval(result)

    error = ApprovalRequiredError.from_result(result, params)

    assert error.tool_name == result.tool_name == "send_email"
    assert error.params == params
    assert error.result is result
    assert error.to_payload()["result_error"] == result.error
    assert error.to_payload()["params"] == params


def test_raise_if_approval_required_raises_for_a_gated_result() -> None:
    params = {"to": "a@example.com", "subject": "hello"}
    executor = SafeToolExecutor({"send_email"}, sleep_fn=lambda _: None)
    result = executor.execute(send_email, params)

    with pytest.raises(ApprovalRequiredError) as excinfo:
        raise_if_approval_required(result, params)

    assert excinfo.value.tool_name == "send_email"
    assert excinfo.value.params == params
    assert excinfo.value.result is result


def test_raise_if_approval_required_passes_through_a_success() -> None:
    executor = SafeToolExecutor(sleep_fn=lambda _: None)
    result = executor.execute(lambda **_: "ok", {}, tool_name="search_web")

    assert raise_if_approval_required(result) is result


def test_raise_if_approval_required_passes_through_an_ordinary_failure() -> None:
    def boom(**_):
        raise RuntimeError("upstream is down")

    executor = SafeToolExecutor(sleep_fn=lambda _: None)
    result = executor.execute(boom, {}, max_retries=0, tool_name="search_web")

    # A failure is not an approval — it must not be converted into one.
    assert result.error is not None
    assert raise_if_approval_required(result) is result


def test_from_result_rejects_a_non_approval_result() -> None:
    """Only the shared predicate decides what an approval is."""
    ordinary_failure = ToolResult(
        tool_name="search_web",
        result=None,
        error="RuntimeError: upstream is down",
        latency_ms=1.0,
    )

    with pytest.raises(ValueError, match="not an approval outcome"):
        ApprovalRequiredError.from_result(ordinary_failure)


def test_from_result_rejects_a_successful_result() -> None:
    success = ToolResult(
        tool_name="search_web", result="ok", error=None, latency_ms=1.0
    )

    with pytest.raises(ValueError):
        ApprovalRequiredError.from_result(success)


def test_gated_tool_never_executes_on_the_path_to_the_error() -> None:
    """send_email raises AssertionError if called; gating must prevent that."""
    executor = SafeToolExecutor({"send_email"}, sleep_fn=lambda _: None)

    result = executor.execute(send_email, {"to": "a@example.com", "subject": "x"})

    with pytest.raises(ApprovalRequiredError):
        raise_if_approval_required(result)


def test_approval_convention_uses_the_registry_marker() -> None:
    """Both modules key off registry.APPROVAL_REQUIRED, not a private copy."""
    executor = SafeToolExecutor({"send_email"}, sleep_fn=lambda _: None)
    result = executor.execute(send_email, {"to": "a@example.com", "subject": "x"})

    assert result.error.startswith(APPROVAL_REQUIRED)
    assert requires_approval(result)
    assert ApprovalRequiredError.from_result(result).tool_name == "send_email"


# ---------------------------------------------------------------------------
# Guards composing
# ---------------------------------------------------------------------------


def test_guards_are_independent() -> None:
    budget = BudgetGuard(max_steps=10)
    permission = PermissionGuard(["search_web"])

    # Under budget and allowed: neither raises.
    budget.check(0.0, 1, 0.0)
    permission.check("search_web")

    # A permission failure is not a budget failure.
    with pytest.raises(PermissionDeniedError):
        permission.check("send_email")
    budget.check(0.0, 1, 0.0)


def test_every_guardrail_error_produces_an_event_payload() -> None:
    errors: list[GuardrailError] = []

    try:
        BudgetGuard(max_steps=1).check(0.0, 1, 0.0)
    except BudgetExceededError as exc:
        errors.append(exc)

    try:
        PermissionGuard([]).check("send_email")
    except PermissionDeniedError as exc:
        errors.append(exc)

    errors.append(ApprovalRequiredError("send_email", params={"to": "a"}))

    for error in errors:
        payload = error.to_payload()
        assert isinstance(payload, dict)
        assert isinstance(payload["error"], str)
        assert isinstance(error.event_type, EventType)
