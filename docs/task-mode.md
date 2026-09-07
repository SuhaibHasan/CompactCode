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

A non-`COMPLETE` status (`BUDGET_EXCEEDED`, `FAILED`, `WAITING_APPROVAL`)
is reported the same way, plainly, with a nonzero exit code — never
printed as if the task succeeded.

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
| `--yes` | off | Auto-approve every gated call this run makes — from an untrusted MCP server, or `git_push`/`open_pull_request` if this project is a git repository (the only things task mode ever gates). Off by default: with no human to ask, a gated call is denied and the model is told why, rather than left unresolved. |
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
than guessing).

Reused directly by anything that wants task mode without the CLI layer —
`agentmeshai.cli.format_summary` is a thin renderer over exactly this
dataclass.

