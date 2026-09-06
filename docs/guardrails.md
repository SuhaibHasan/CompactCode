# Budget ceilings, permissions, and approval gating

`agentmeshai.guardrails` is the enforcement layer: three guards
(`BudgetGuard`, `PermissionGuard`, and the approval flow) plus a base
exception, `GuardrailError`, that every breach subclasses. Every breach
carries structured attributes — not just a message string — because these
are meant to be logged as `Event` payloads, not just printed.

## `GuardrailError.to_payload()`

Every guardrail exception implements `.to_payload() -> dict`, and every one
also sets `.event_type` to the `EventType` it should be recorded as. This
is a deliberate contract:

```python
from agentmeshai.models import Event

Event(type=err.event_type, payload=err.to_payload(), agent_name="researcher")
```

is a complete, valid construction on its own — no transformation needed —
and the resulting payload is JSON-safe, so it survives an `EventLog` round
trip. `Agent` relies on exactly this when it catches a guard's exception
and logs it.

## `BudgetGuard`

```python
from agentmeshai.guardrails import BudgetGuard, BudgetExceededError

guard = BudgetGuard(max_cost_usd=1.50, max_steps=10, max_wall_clock_seconds=300.0)
# any argument may be None for "unlimited" — a guard with all three None
# permits everything

guard.check(current_cost=0.5, current_steps=3, elapsed_seconds=12.0)  # ok

try:
    guard.check(current_cost=1.50, current_steps=3, elapsed_seconds=12.0)
except BudgetExceededError as err:
    err.limit           # "cost_usd" | "steps" | "wall_clock_seconds"
    err.limit_value      # 1.50
    err.current_value    # 1.50
    err.current_cost_usd, err.current_steps, err.elapsed_seconds  # full state at the breach
```

`check()` is a **pre-flight gate**: it raises once a ceiling is **reached**
(`current_value >= limit_value`), not only once it's been passed. A run
configured for 10 steps that has already taken 10 is done — `check()`
before an eleventh call raises rather than allowing it. If several
ceilings are breached simultaneously, the first checked wins, in a fixed
order: `BudgetGuard.CHECK_ORDER == ("cost_usd", "steps", "wall_clock_seconds")`.

## `PermissionGuard`

```python
from agentmeshai.guardrails import PermissionGuard, PermissionDeniedError

PermissionGuard().check("delete_file")             # None -> every tool is allowed
PermissionGuard(["search_web"]).check("search_web")  # in the allowlist -> ok

try:
    PermissionGuard([]).check("search_web")
except PermissionDeniedError as err:
    err.tool_name       # "search_web"
    err.allowed_tools    # []
```

**`None` and `[]` are deliberately different states.** `None` means "no
restriction — every tool is allowed." `[]` means "no tools are allowed" —
a dynamically built allowlist that happens to come out empty **fails
closed**, rather than silently permitting everything, which is the more
dangerous failure mode to have by accident.

A denial's `.event_type` is `EventType.PERMISSION_DENIED` — its own
category in the event log, not folded into the generic `AGENT_ERROR`
bucket, so denials are queryable on their own.

## Approval gating

Approval has one job split across two representations, deliberately kept
in sync (see [`registry.md`](registry.md#the-approval-gating-convention)):
`registry.requires_approval(result)` is the single predicate that decides
whether a `ToolResult` means "a human must sign off," and
`ApprovalRequiredError` is that same signal as an exception, for callers
who'd rather raise than check a sentinel.

```python
from agentmeshai.guardrails import ApprovalRequiredError, raise_if_approval_required
from agentmeshai.registry import requires_approval

if requires_approval(result):
    err = ApprovalRequiredError.from_result(result, params)  # carries the ToolResult

# or, inline:
result = raise_if_approval_required(result, params)  # raises, or returns result unchanged
```

`ApprovalRequiredError.from_result()` **rejects** any result
`requires_approval()` doesn't accept — an ordinary tool failure can never
be laundered into an approval request through this path.

### `ApprovalManager`

Tracks paused tool calls **across every run**, so a reviewer works one
queue rather than polling individual agents:

```python
from agentmeshai.guardrails import ApprovalManager

manager = ApprovalManager()  # in-memory dict, keyed by (run_id, event_id) —
                              # production wants a database or queue behind this

manager.request(run_id, event_id, tool_name, params, agent_name="researcher")
manager.list_pending()            # every unresolved request, across all runs
manager.list_pending(run_id="x")  # scoped to one run

event = manager.resolve(run_id, event_id, approved=True, resolver_note="looks fine")
# -> an APPROVAL_GRANTED or APPROVAL_DENIED Event, logged if you pass log=... or
#    the manager was constructed with one
```

`resolve()` raises `ValueError` if the request was already resolved —
re-deciding would let a denied call be quietly approved afterward, or vice
versa. Resolved requests stay in the manager (queryable via
`manager.get(run_id, event_id)`) rather than being dropped, for the audit
trail.

`Agent` and `Orchestrator` both accept an `approval_manager=` — pass the
**same instance** to every agent in a multi-agent run so one queue covers
the whole orchestration (see
[`orchestrator.md`](orchestrator.md#approval-gating-across-nodes)).
