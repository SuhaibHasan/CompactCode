# Task mode — `agentmeshai.task_mode`, `agentmeshai.cli`

`compy do "<task description>"` — the first CLI command built on this
repository. It's the single-agent tool-use loop
([`agent.md`](agent.md)) exactly as it already existed, pointed at Step 1's
file-editing/shell tools ([`tools.md`](tools.md)), with Step 2's context
optimizer ([`context-optimizer.md`](context-optimizer.md)) and Step 3's
model router ([`router.md`](router.md)) both available as opt-in flags.
Nothing here is a new execution mechanism — `run_task` picks a sane
default budget, registers the right tools against the right project
root, and turns the resulting `RunState` into a summary.

## Usage

```bash
compy do "Add a docstring to the parse_config function" --project-root ./myproject
```

```
Status: COMPLETE

Added a docstring to parse_config() explaining its return shape.
Verified with `pytest tests/test_config.py` (exit 0).

Files changed (1):
  - myproject/config.py

Commands run (1):
  - pytest tests/test_config.py  [ok]

Tokens used: 3204 in / 412 out / 3616 total
Estimated cost: $0.0159
```

A non-`COMPLETE` status (`BUDGET_EXCEEDED`, `FAILED`, `WAITING_APPROVAL`,
or, with `--plan`, `PLAN_REJECTED`) is reported the same way, plainly,
with a nonzero exit code — never printed as if the task succeeded.

## Flags

| Flag | Default | What it does |
|---|---|---|
| `--project-root` | `.` | Sandbox root for `read_file`/`write_file`/`apply_patch`/`glob_files`/`search_text`/`run_command`/`read_image` (`web_fetch` is also available, but isn't sandboxed to this — see [`tools.md`](tools.md#web_fetchurl)). If this is a git repository, the [git tools](tools.md#git-tools) are also registered automatically — no flag needed. If it has a `COMPY.md`, its content is prepended to the system prompt — see [`memory.md`](memory.md). |
| `--model` | `claude-sonnet-5` | Direct model choice with no router; forces this model over the router's own default with one. |
| `--max-cost` | `2.0` (USD) | Hard budget ceiling — the "sane default per-task budget," override per invocation. |
| `--max-steps` | `30` | Hard ceiling on reasoning/tool-call steps. |
| `--max-wall-clock` | `600` (seconds) | Hard ceiling on wall-clock run time. |
| `--confine-command-paths` | off | Refuse a `run_command` call whose arguments (including the command name) resolve outside `--project-root`. Heuristic, not real filesystem mediation — see [`tools.md`](tools.md#run_commandcmd-timeoutnone). |
| `--mcp-config PATH` | off | Connects one or more MCP servers' tools in. See [MCP tools](#mcp-tools) below and [`mcp.md`](mcp.md). |
| `--yes` | off | Auto-approve every gated call this run makes — from an untrusted MCP server, `git_push`/`open_pull_request` if this project is a git repository, or (with `--plan`) the proposed plan itself. Off by default: with no human to ask, a gated call is denied and the model is told why, rather than left unresolved. |
| `--plan` | off | Propose a plan first (a read-only exploration call) and show it before running the task — see [Planning](#planning---plan) below. Off by default: plans and executes in one continuous loop, as before. |
| `--router-settings PATH` | off | Enables `ModelRouter` from a settings file (see [`router.md`](router.md)). |
| `--optimize` / `--no-optimize` | on | Toggles `ContextOptimizer`. On by default *for this CLI specifically* — a product-level default, not a change to the framework's own neutrality (`Agent(context_optimizer=...)` still defaults to `None`/off). |
| `--event-log PATH` | off | Records the run for later replay. |
| `--metrics PATH` | off | Shared JSONL metrics file for both compression and routing decisions. |

## MCP tools

`--mcp-config` connects external MCP servers' tools in, same as the
other modes ([`mcp.md`](mcp.md)). Task mode is unattended — nothing here
waits for a human to resolve a pause — so an untrusted server's gated
call is resolved by policy instead: `--yes` approves every one; without
it (the default), every one is denied and the model is told why, exactly
like a human's "no" would be, rather than the run being left stuck at
`WAITING_APPROVAL` with nobody to answer it.

## Git tools

If `--project-root` is a git repository, the [git tools](tools.md#git-tools)
(`git_status`/`git_diff`/`git_log`/`git_add`/`git_commit`/`git_branch`/
`git_push`, and `open_pull_request` if `gh` is installed and the remote
is a GitHub one) are registered automatically — no flag turns this on
or off. The system prompt tells the model these exist and to check
`git_status` first if it's unsure of the current state, then commit its
change with a clear message once verified rather than leaving it
uncommitted. `git_push`/`open_pull_request` are gated exactly like an
untrusted MCP tool call — resolved by `--yes`, same as [MCP
tools](#mcp-tools) above, since `run_task`'s resolution loop treats
every gated call the same regardless of source.

## Project memory

If `--project-root` has a `COMPY.md`, its content is prepended to the
system prompt on every run — conventions, gotchas, or context recorded
by a person via `/remember` (in `compy chat`) or `compy remember`, never
by the model itself. See [`memory.md`](memory.md) for the full picture,
including why a note recorded during one `compy do` run can only ever
help a *later* invocation, not the one still running.

## Planning (`--plan`)

Without `--plan`, task mode plans and executes in one continuous loop —
the model decides what to do and does it in the same breath, with
nothing to approve before the first file changes. `--plan` inserts a
real planning phase first:

1. A separate, read-only agent run explores the project — only
   `read_file`/`glob_files`/`search_text` available to it (see
   [`register_read_only_tools`](tools.md#register_read_only_tools)),
   nothing that could change anything — and proposes a plan: a short
   summary plus an ordered list of concrete steps.
2. That plan is shown to a human (or, under `--yes`, auto-approved)
   before anything else happens. Reject it and nothing runs at all —
   `TaskSummary.status` comes back `"PLAN_REJECTED"`, a deliberately
   distinct value from `"FAILED"` (a human saying no isn't a system
   failure, the same distinction [`fix-mode.md`](fix-mode.md) draws
   between `"skipped"` and `"failed"`).
3. On approval, the existing execution loop runs exactly as it always
   has — the approved plan is folded into the task description as extra
   context, not a script it must follow verbatim. The execution agent
   still makes its own tactical tool-call decisions turn by turn, and
   can deviate from the plan if it explains why in its final answer.

```bash
compy do "Add rate limiting to the API" --plan --project-root ./myproject
```

```
--- Proposed plan for: Add rate limiting to the API ---
Add a token-bucket rate limiter as middleware, applied to every route.
  1. Read api/middleware.py to see the existing middleware chain.
  2. Add a RateLimiter class in api/middleware.py (in-memory token bucket).
  3. Wire it into the middleware chain in api/app.py.
  4. Add a test in tests/test_middleware.py for a request exceeding the limit.
Proceed with this plan? [y/N]: y

Status: COMPLETE

Plan: Add a token-bucket rate limiter as middleware, applied to every route.
  1. Read api/middleware.py to see the existing middleware chain.
  2. Add a RateLimiter class in api/middleware.py (in-memory token bucket).
  3. Wire it into the middleware chain in api/app.py.
  4. Add a test in tests/test_middleware.py for a request exceeding the limit.

Added RateLimiter and wired it into the middleware chain. Verified with
pytest tests/test_middleware.py (exit 0).

Files changed (2):
  - myproject/api/middleware.py
  - myproject/api/app.py
...
```

The planning call uses its own small, fixed budget
(`DEFAULT_PLAN_MAX_COST_USD`/`DEFAULT_PLAN_MAX_STEPS`/
`DEFAULT_PLAN_MAX_WALL_CLOCK_SECONDS` — $0.50 / 10 steps / 120 seconds),
layered on top of the execution budget `--max-cost`/`--max-steps`/
`--max-wall-clock` control, never subtracted from it. A planning run
that hits its own budget, or whose response can't be parsed as
`{"summary": "...", "steps": [...]}`, is reported plainly (`"BUDGET_EXCEEDED"`
or `"FAILED"`) and stops there — the execution loop never starts.
`TaskSummary.total_input_tokens`/`total_output_tokens`/`total_cost_usd`
include both legs whenever a plan actually ran.

Library callers use `plan=True` and a `plan_approve_fn: Callable[[PendingPlan], bool]`
on `run_task()` directly — the same run-level-approval shape
`fix_mode.run_fix`'s `open_pr`/`pr_approve_fn` already has. Omitting
`plan_approve_fn` while `plan=True` raises `ValueError` immediately,
before any model call.

## Budget behavior

`max_cost_usd`/`max_steps`/`max_wall_clock_seconds` map directly onto
`AgentConfig`'s existing fields — task mode adds no enforcement of its
own, only sane defaults and a flag to override each one. A run that hits
its ceiling comes back with `status: "BUDGET_EXCEEDED"` and
`budget_exceeded: True`, with `files_changed`/`commands_run` reflecting
whatever actually happened before the ceiling — never silently continued
past it, and never reported as if it were a normal completion.

## `TaskSummary`

`run_task()` returns a `TaskSummary` — `status`, `final_answer`,
`files_changed` (distinct paths touched via `write_file`/`apply_patch`,
in the order first touched), `commands_run` (every `run_command` call
and its `returncode`), `total_input_tokens`/`total_output_tokens`, and
`total_cost_usd` (from the run's own event log — see
[`event-log.md`](event-log.md) for why this is an estimate, not a billed
amount, and note that routing to a non-Anthropic model needs a pricing
entry in `event_log.DEFAULT_PRICING`, or costing the run raises rather
than guessing). `plan` — a `PendingPlan` (`goal`/`summary`/`steps`) — is
set whenever `--plan` was used, `None` otherwise; see
[Planning](#planning---plan) above.

Reused directly by anything that wants task mode without the CLI layer —
`agentmeshai.cli.format_summary` is a thin renderer over exactly this
dataclass.

## Known limitations

- **`--plan`'s own budget isn't exposed as a CLI flag.** `--max-cost`/
  `--max-steps`/`--max-wall-clock` all govern the execution leg only;
  the planning call's small, fixed budget is a module constant for now
  (see [Planning](#planning---plan) above) — a real limit if a project
  is large enough that 10 read-only steps genuinely isn't enough to form
  a plan.
- **No `/plan` in `compy chat`.** `--plan` is `compy do`'s own flag;
  there's no equivalent slash command bringing the same planning phase
  into an interactive chat session, the same scope boundary `--open-pr`
  drew against `/scan-fix` (see [`fix-mode.md`](fix-mode.md#known-limitations)).
- **Approve or reject only — no editing the plan.** The same shape every
  other approval gate in this codebase has (`apply_patch`, `git_push`,
  `--open-pr`'s PR step): a human can't ask for a specific step to
  change and re-propose from there in one round; rejecting and asking
  again is the only way to redirect.

