# agentmeshai documentation

Reference documentation for each capability, grounded in the actual code —
every signature below was pulled from `inspect.signature` against the
installed package, and the runnable snippets were executed against it
before being written down. If something here and the code disagree, the
code is right; open an issue.

For the pitch and current limitations, see the [top-level README](../README.md).
For end-to-end runnable programs, see [`../examples/`](../examples/).

## Capability map

| Doc | Module | What it covers |
|---|---|---|
| [`event-log.md`](event-log.md) | `agentmeshai.event_log` | Append-only recording, JSONL persistence, per-model cost tracking, deterministic replay, divergence detection |
| [`registry.md`](registry.md) | `agentmeshai.registry` | Tool registration, the Anthropic `tools` wire format, result caching, safe (non-raising, retrying) execution |
| [`guardrails.md`](guardrails.md) | `agentmeshai.guardrails` | Budget ceilings, tool allowlists, human approval gates, the queue that tracks paused calls |
| [`agent.md`](agent.md) | `agentmeshai.agent` | The single-agent loop: what happens on every iteration, pausing for approval, resuming, replaying a recorded run |
| [`orchestrator.md`](orchestrator.md) | `agentmeshai.orchestrator` | Multi-agent DAGs: dependency graphs, concurrent waves, a global budget on top of per-agent ones, orchestration-level replay and resume |
| [`tools.md`](tools.md) | `agentmeshai.tools` | `read_file`, `write_file`, `apply_patch` (hash-checked conflict detection), `glob_files`/`search_text` (fast, read-only codebase search, auto-excluding build/VCS directories), `run_command` (sandboxed, timeout-enforced, output-truncated), `web_fetch` (read-only, http/https only, a basic SSRF guard on the host and every redirect hop), `read_image` (the one tool result that isn't text — a real `image` content block, not stringified base64), and — auto-detected whenever the project is a git repository, no flag needed — `git_status`/`git_diff`/`git_log`/`git_add`/`git_commit`/`git_branch`/`git_push` (no `--force`) and `open_pull_request` (when `gh` is installed and the remote is a GitHub one) |
| [`context-optimizer.md`](context-optimizer.md) | `agentmeshai.context_compression` | Compresses oversized tool results before they reach the model, toggleable per run, replay-safe (including the LLM-fallback path), one JSONL metrics line per tool call |
| [`router.md`](router.md) | `agentmeshai.router` | Config-driven provider/model selection per call, manual override, a hard refusal (never a silent fallback) for non-US-hosted providers without opt-in, thin uniform provider adapters (Anthropic; OpenAI-compatible, covering OpenAI/DeepSeek/Gemini/Groq and, from settings alone with no code change, any other OpenAI-wire-compatible host), one JSONL metrics line per call |
| [`task-mode.md`](task-mode.md) | `agentmeshai.task_mode`, `agentmeshai.cli` | The `compy do "<task>"` CLI command: a sane default budget, Step 1's tools wired to Step 2's optimizer and Step 3's router, a summary of files changed, commands run, tokens, and cost, and `--plan` — a read-only planning call proposing a plan a human approves before the execution loop runs at all |
| [`scan-mode.md`](scan-mode.md) | `agentmeshai.scan_mode` | The `compy scan [path]` CLI command: a hand-wired scan/aggregate/report task graph over `Orchestrator`, read-only scan nodes, Python-assigned finding ids, `findings.json` for a later fix step, `merge_findings` for re-scanning the same report without losing fixed/open status, and `verify_finding` for rechecking one finding on its own |
| [`fix-mode.md`](fix-mode.md) | `agentmeshai.fix_mode` | The `compy fix <finding-id>` / `compy fix --all --file <path>` CLI commands: one finding at a time through the single-agent loop, `apply_patch` gated behind the framework's own approval mechanism, outcomes (fixed/skipped/failed) computed from the run's own events rather than the model's self-report, and `--open-pr` to commit every fix in a run onto one new branch and open one pull request for all of them |
| [`chat-mode.md`](chat-mode.md) | `agentmeshai.chat_mode`, `agentmeshai.cli` | The `compy chat` CLI command (also `compy` with no subcommand): a persistent, multi-turn REPL built on `Agent`'s new `run_turn`/`resume_turn` methods, history that survives across turns in a live in-memory message list, the same approval gate as fix mode (multiple pauses per turn allowed), running token/cost totals via `/cost` and a session summary on exit, `/scan`/`/scan-fix`/`/scan-verify` slash commands bringing scan mode and fix mode into the same session, and mid-run interruption (type + Enter while a turn is running to redirect it) via `cancel_check` |
| [`mcp.md`](mcp.md) | `agentmeshai.mcp_integration` | Connects external MCP servers' tools onto an ordinary `ToolRegistry` (namespaced, approval-gated by default, replay-safe with zero special-casing), via a background-thread sync/async bridge — wired into `compy do`/`compy fix`/`compy chat` |
| [`memory.md`](memory.md) | `agentmeshai.memory` | A checked-in `COMPY.md` file read into `compy do`/`compy fix`/`compy chat`'s system prompt every run, appended to only on explicit request (`/remember` in chat, `compy remember` from the CLI) — never by the model deciding for itself |

## Reading order

If you're new to the repo:

1. **`event-log.md`** first — every other module either writes to this or
   reads structured errors shaped for it. The replay/divergence model here
   is the thing the rest of the framework is built around.
2. **`registry.md`** and **`guardrails.md`** — the two things an `Agent`
   composes together.
3. **`agent.md`** — how a single run actually proceeds, step by step.
4. **`orchestrator.md`** — last among the framework docs, because it's
   `Agent` run many times over a dependency graph, sharing one log;
   nothing in it is a new primitive.
5. **`tools.md`** — the first thing built *on* the framework rather than
   part of it: ordinary tools registered through `registry.md`'s
   `ToolRegistry`, nothing more.
6. **`context-optimizer.md`** — because it touches `agent.md`'s loop
   (compression) and `event-log.md`'s replay (the `CONTEXT_COMPRESSION`
   event) at once; read those two first.
7. **`router.md`** — independent of the optimizer (the two only meet by
   optionally sharing a metrics file), but still sits in `agent.md`'s
   loop, so read that first.
8. **`task-mode.md`** — it's `tools.md`, `context-optimizer.md`, and
   `router.md` wired together behind a CLI command, no new primitive of
   its own.
9. **`scan-mode.md`** — the one place `orchestrator.md`'s task graph,
   not `agent.md`'s single-agent loop, is what a CLI command actually
   runs.
10. **`fix-mode.md`** — back to the single-agent loop, this time reading
    `scan-mode.md`'s output and exercising `guardrails.md`'s approval gate
    for real, end to end.
11. **`chat-mode.md`** — the one mode that needed new primitives on
    `agent.md`'s own `Agent` (`run_turn`/`resume_turn`) rather than just
    composing the existing ones, so it depends on everything above it.
12. **`mcp.md`** — last; an external-tool source registered the same way
    `tools.md`'s own tools are, wired into `task-mode.md`/`fix-mode.md`/
    `chat-mode.md` (each resolving a gated call differently — a blanket
    policy, a one-per-finding decision, or a real human prompt — so read
    all three first).
13. **`memory.md`** — the smallest module here: no new tool, no new
    agent primitive, just one seam (`build_system_prompt`) every mode in
    `task-mode.md`/`fix-mode.md`/`chat-mode.md` calls at construction
    time, so it reads easily last.

## Module layout

```
agentmeshai/
  models.py         # ToolSchema, ToolResult, EventType, Event, AgentConfig, RunState, RunStatus
  event_log.py       # EventLog, ReplayLog, CostTracker, hash_input
  registry.py        # ToolRegistry, ToolCache, SafeToolExecutor
  guardrails.py       # BudgetGuard, PermissionGuard, ApprovalManager, structured exceptions
  agent.py           # Agent — the single-agent loop
  orchestrator.py     # Orchestrator, TaskNode — the multi-agent DAG
  context_compression.py  # ContextOptimizer — wires context_optimizer into the loop, replay-safely
  router.py           # ModelRouter, RouterSettings, ProviderAdapter, AnthropicAdapter, OpenAICompatibleAdapter
  task_mode.py         # run_task, TaskSummary, PendingPlan — the `compy do` engine (incl. --plan)
  scan_mode.py          # run_scan, Finding, ScanSummary — the `compy scan` engine
  fix_mode.py           # run_fix, fix_finding, FixSummary — the `compy fix` engine
  chat_mode.py          # ChatSession, ChatSessionSummary — the `compy chat` engine
  mcp_integration.py    # MCPToolset, MCPServerConnection — external MCP servers as tools
  memory.py             # build_system_prompt, append_memory_note — COMPY.md, read every run, appended to via /remember
  cli.py                # argparse entry point installed as the `compy` console script
  tools/
    filesystem.py     # FileEditingTools — read_file, write_file, apply_patch
    search.py          # SearchTools — glob_files, search_text
    shell.py           # CommandRunner — run_command
    web.py             # WebFetcher — web_fetch
    image.py           # ImageTools — read_image
    git.py             # GitTools, is_git_repo — git_status/git_diff/git_log/git_add/git_commit/git_branch/git_push/open_pull_request

context_optimizer/    # vendored from CompactAI — classification, compression, cache-control placement
```
