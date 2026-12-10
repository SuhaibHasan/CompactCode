# Tool registry, result cache, and safe execution

`agentmeshai.registry` is what an `Agent` composes to know which tools
exist, avoid redundant calls within a run, and run a tool without letting
its failure — or a pending approval — take down the loop around it.

## `ToolRegistry`

```python
from agentmeshai.registry import ToolRegistry
from agentmeshai.models import ToolSchema

def search_web(query: str) -> dict:
    return {"query": query, "hits": [...]}

registry = ToolRegistry()
registry.register(
    ToolSchema(
        name="search_web",
        description="Search the web for a query.",
        params={"query": {"type": "string", "description": "The search query."}},
        required=["query"],
    ),
    search_web,
)

registry.get("search_web")          # -> the search_web function
registry.get_schema("search_web")   # -> the ToolSchema
registry.all_schemas()              # -> list[ToolSchema], registration order
registry.to_anthropic_tools()       # -> the Messages API `tools` parameter
```

`to_anthropic_tools()` renders every registered schema into the exact
wire shape `client.messages.create(tools=...)` expects:

```python
[{
    "name": "search_web",
    "description": "Search the web for a query.",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "The search query."}},
        "required": ["query"],
    },
}]
```

Each call returns a **deep copy** — annotating or mutating the rendered
tools (including a nested parameter schema) can never corrupt the
registry's own copies.

`register()` raises `DuplicateToolError` on a name collision unless you
pass `replace=True`, `TypeError` if `func` isn't callable, and `ValueError`
if `required` names a parameter `params` doesn't declare (the API would
reject that shape anyway, far from where the mistake was made).

## `ToolCache`

A TTL, in-memory cache of tool results, **separate from the replay log on
purpose**: the cache reduces redundant calls *within* one live run (ask the
same tool the same question twice, pay once); the replay log reproduces a
*past* run exactly. A cache hit is an optimization free to expire; a replay
hit is a correctness guarantee that must not. They are never backed by the
same mechanism.

```python
from agentmeshai.registry import ToolCache

cache = ToolCache(default_ttl_seconds=3600)

cache.get("search_web", {"query": "agents"})            # None on a miss
cache.set("search_web", {"query": "agents"}, result)     # default TTL applies
cache.set("search_web", {"query": "agents"}, result, ttl_seconds=60)
cache.set("search_web", {"query": "agents"}, result, ttl_seconds=None)  # never expires
cache.set("search_web", {"query": "agents"}, result, ttl_seconds=0)     # declines to cache at all
```

Keys are `md5(tool_name + canonical-JSON(params))` with a null-byte
separator, so `("ab", {})` and `("a", {"b": ...})` can never collide, and
argument key ordering never causes a spurious miss. Expiry is checked
lazily on read against an **injectable monotonic clock** (`time_fn=`),
which is how the test suite advances TTLs without sleeping and why the
cache can't be fooled by a wall-clock change.

A cached `None` is indistinguishable from a miss through `get()` — use
`cache.has(name, params)` when that distinction matters; it reports
liveness without moving the hit/miss counters.

## `SafeToolExecutor`

Turns every outcome of a tool call — success, exception, exhausted
retries, or an approval gate — into a `ToolResult`, never an exception:

```python
from agentmeshai.registry import SafeToolExecutor

executor = SafeToolExecutor(requires_confirmation={"send_email"})
result = executor.execute(search_web, {"query": "agents"}, max_retries=2)
# result.error is None on success; describes the failure otherwise
```

`max_retries=2` means **3 total attempts** (the first, plus two retries),
sleeping `backoff_base_seconds * 2**attempt` between them (exponential
backoff, injectable via `sleep_fn=`). Only `Exception` is caught —
`KeyboardInterrupt` and `SystemExit` still propagate, so a runaway agent
loop is always stoppable from outside.

### The approval-gating convention

A tool named in `requires_confirmation` is refused **before it is ever
called** — `func` is never invoked, `latency_ms` is `0.0`:

```python
result = executor.execute(send_email, {"to": "a@example.com"}, tool_name="send_email")
# result.error == "approval_required: tool 'send_email' is gated behind an
#                  approval and was not executed. ..."
```

This is the **single, shared convention** the rest of the framework
depends on. Rather than adding a field to `ToolResult`, an approval outcome
is an error string prefixed with `registry.APPROVAL_REQUIRED`, and
`registry.requires_approval(result)` is the one predicate that decides
whether a result means "a human must approve this" versus "this ran and
failed":

```python
from agentmeshai.registry import requires_approval

if requires_approval(result):
    ...  # -> agentmeshai.guardrails.ApprovalRequiredError.from_result(result)
```

`agentmeshai.guardrails.ApprovalRequiredError` (see
[`guardrails.md`](guardrails.md#approvalrequirederror)) wraps this same
`ToolResult` rather than re-deriving the condition — the two modules can
never disagree about what counts as an approval.
