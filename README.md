# CompactCode

A coding agent, built on top of the [agentmeshai](https://github.com/SuhaibHasan/AgentMeshAI)
multi-agent orchestration framework — its event log, replay, budget
guardrails, and approval gate are inherited as-is; this repository adds the
tools and CLI surface that turn that framework into an agent you can point
at a real codebase.

**Status: early.** File-editing, search, web, image, and git tools
(`read_file`, `write_file`, `apply_patch`, `glob_files`, `search_text`,
`run_command`, `web_fetch`, `read_image`, `git_status`/`git_diff`/
`git_log`/`git_add`/`git_commit`/`git_branch`/`git_push`/
`open_pull_request`), a context optimizer that compresses
oversized tool output before it reaches the model, a model router that
chooses which provider handles each call, project memory (a checked-in
`COMPY.md`, read into every run), and five CLI commands built on all of
that — `compy do "<task>"` (single-agent), `compy scan [path]`
(a parallel task-graph code review), `compy fix <finding-id>`
(approval-gated fixes for what scan found), `compy chat`
(a persistent, multi-turn REPL), and `compy remember "<note>"` (record a
project convention for every future run) — are what's here so far. This
completes the full build sequence; see [Build sequence](#build-sequence)
below.

Running `compy` with no subcommand at all is the primary, interactive
surface — it's exactly `compy chat`. `scan`/`fix` are also reachable from
inside that same session as `/scan [path]`, `/scan-fix <report> <id>`,
and `/scan-verify <report> <id>` (a finding fixed by hand instead, that
this recheck can confirm and mark resolved) — see
[`docs/chat-mode.md`](docs/chat-mode.md#slash-commands). `do`/`scan`/`fix`
remain their own subcommands too, for scripting.

```bash
pip install -e ".[dev]"
compy   # starts an interactive chat session in the current directory
compy do "Add a docstring to the parse_config function" --project-root ./myproject
```

## Why agentmeshai as the foundation

- **What exactly happened, and can I make it happen again?** Runs are
  built around an append-only event log, so a run can be deterministically
  replayed from its recorded events instead of re-invoking non-deterministic
  LLM and tool calls.
- **Can a human step in before something irreversible happens?** Approval
  gates are a first-class part of agent configuration — any tool, including
  `write_file` and `apply_patch`, can be marked as requiring explicit human
  sign-off before it executes.
- **What stops an agent loop from burning through your budget?** Every
  agent has ceilings on cost, step count, and wall-clock time, checked
  before each call, so spend is bounded by what is already in flight.

The upstream `agentmeshai` framework kept its dependency footprint to just
the `anthropic` SDK plus the standard library. Wiring the context optimizer
directly into `agent.py` (rather than behind a lazy, optional import)
ends that: `tiktoken`, `pydantic`, and `rapidfuzz` — the vendored
`context_optimizer` package's own dependencies — are now hard requirements
of this repo, needed to even import `agentmeshai.agent`, whether or not a
given run configures a `ContextOptimizer`.

## What works

- **Event log** — append-only recording, JSONL persistence, per-model cost
  tracking, deterministic replay, and divergence detection.
  → [`docs/event-log.md`](docs/event-log.md)
- **Tool registry** — schema/implementation registration, Anthropic `tools`
  rendering, a TTL result cache, and an executor that turns tool failures
  into results instead of exceptions.
  → [`docs/registry.md`](docs/registry.md)
- **Guardrails** — per-agent and global budget ceilings, tool allowlists,
  and approval gating, all raising structured errors that double as event
  payloads.
  → [`docs/guardrails.md`](docs/guardrails.md)
- **Agent** — the single-agent loop, replayable, and pausable for human
  sign-off with a resume that rebuilds the conversation from the event log
  rather than from memory (so a pause survives a process restart).
  → [`docs/agent.md`](docs/agent.md)
- **Orchestrator** — a task DAG whose independent nodes run concurrently,
  passing each node's answer into its dependents' goals, recording into one
  shared log that the whole multi-agent run can be replayed and resumed from.
  → [`docs/orchestrator.md`](docs/orchestrator.md)
- **File-editing, search, shell, web, image, and git tools** — `read_file`,
  `write_file`, `apply_patch` (hash-checked conflict detection against a
  unified diff), `glob_files`/`search_text` (fast, read-only file/content
  search, auto-excluding `.git`/`node_modules`/`.venv`/build directories —
  no more shelling out to `find`/`grep` through `run_command`),
  `run_command` (sandboxed to the project root, timeout-enforced,
  output-truncated), `web_fetch` (read-only, http/https only, a basic
  SSRF guard rejecting a host that doesn't resolve to a public address —
  checked again on every redirect hop), `read_image` (the one tool
  result in this repository that isn't text — a real `image` content
  block the model looks at, not stringified base64), and — auto-detected,
  no flag needed, whenever the project is a git repository —
  `git_status`/`git_diff`/`git_log`/`git_add`/`git_commit`/`git_branch`/
  `git_push` (no `--force`, structurally) and `open_pull_request` (when
  `gh` is installed and the remote is a GitHub one), all registered
  through the same `ToolRegistry` as any other tool.
  → [`docs/tools.md`](docs/tools.md)
- **Context optimizer** — compresses oversized tool-result text (pytest
  output, stack traces) before it reaches the model, toggleable per run,
  with one JSONL metrics line per tool call and full replay-safety —
  including the LLM-fallback compression path, which is itself recorded
  and replayed rather than ever re-invoked live. Vendored from
  [CompactAI](https://github.com/SuhaibHasan/CompactAI).
  → [`docs/context-optimizer.md`](docs/context-optimizer.md)
- **Model router** — config-driven default model and enabled providers,
  a per-run manual override, and a hard refusal (never a silent fallback)
  for any provider marked as needing an explicit opt-in — DeepSeek in the
  example settings, but the mechanism applies to any non-US-hosted
  provider. Anthropic, OpenAI, DeepSeek, Gemini (via its own OpenAI-
  compatibility endpoint), and Groq (the default host for Llama models,
  now that Meta's own Llama API is retired) are named built-ins, but
  naming one is a convenience, not a requirement: **any other provider
  that sets `base_url` in its settings — Together AI, Fireworks,
  DeepInfra, a self-hosted vLLM/Ollama endpoint, any OpenAI-wire-
  compatible host — works from settings alone, no code change.** Thin,
  uniform provider adapters mean the agent loop never knows which
  provider actually answered a call.
  → [`docs/router.md`](docs/router.md)
- **Task mode** — the `compy do "<task>"` CLI command: a sane default
  per-task budget (overridable via flags), Step 1's tools wired through
  Step 2's optimizer and Step 3's router, and a completion summary —
  files changed, commands run and their exit codes, tokens used, and an
  estimated cost. A hit budget is reported plainly, never silently
  exceeded or dressed up as success. `--plan` splits planning from
  execution: a read-only exploration call proposes a plan first, a
  human approves or rejects it (nothing runs on rejection), and only
  then does the existing execution loop run — seeded with the approved
  plan as context, not a rigid script it must follow.
  → [`docs/task-mode.md`](docs/task-mode.md)
- **Scan mode** — the `compy scan [path]` CLI command: a hand-wired
  scan/aggregate/report task graph over `Orchestrator` (not the
  single-agent loop — reviewing N independent files is genuinely
  parallel work), scan nodes that are read-only *by construction*
  (only `read_file`/`glob_files`/`search_text` are ever registered for
  them — never `write_file`/`apply_patch`/`run_command`, not just
  prompted not to touch anything else), Python-assigned finding ids so
  `findings.json` is always internally consistent, and compression
  stats reported first and prominently — this is the highest-token-
  volume mode in the repo. Re-running a scan against an existing report
  merges into it (`merge_findings`) instead of overwriting it: an
  already-`"fixed"` finding stays fixed even if this run's model doesn't
  redetect it, a still-`"open"` one keeps its id with refreshed content,
  and only a genuinely new finding gets a new one.
  → [`docs/scan-mode.md`](docs/scan-mode.md)
- **Fix mode** — `compy fix <finding-id>` / `compy fix --all --file <path>`:
  reads a scan finding, proposes exactly one patch through the same
  single-agent loop task mode uses, and pauses on the framework's own
  approval gate — no parallel confirmation mechanism — showing the real
  diff and the model's reasoning before anything applies. Outcome
  (fixed/skipped/failed — patch conflict or a test failing afterward are
  both `failed`, distinctly explained) is computed from the run's own
  events, not the model's self-report. `--open-pr` changes what happens
  to an approved fix: instead of leaving it in the working tree, every
  finding in the run shares one new branch, and once they're all done,
  the ones actually fixed are committed, pushed, and opened as one pull
  request — after one more, separate confirmation on top of each
  finding's own patch approval. `git_add`/`git_commit`/`git_branch`/
  `git_push` simply aren't registered for any finding while `--open-pr`
  is orchestrating a run, so there's nothing for a model to commit or
  push mid-finding in the first place.
  → [`docs/fix-mode.md`](docs/fix-mode.md)
- **Chat mode** — `compy chat` (also `compy` with no subcommand at all):
  a persistent, multi-turn REPL built on two new `Agent` methods
  (`run_turn`/`resume_turn`) that hold the conversation in a live,
  in-memory message list instead of `run`/`resume`'s one-run-at-a-time,
  reconstruct-from-events model — so a later turn can refer back to an
  earlier one. File edits still pause on the same approval gate fix mode
  uses (a real prompt before every `apply_patch` by default,
  `--auto-approve` to skip it for the whole session), token-by-token
  streaming of each answer by default (`--no-stream` to disable), running
  token/cost totals after every turn, `/cost` on demand, session-wide
  budget ceilings on top of the per-turn ones, and a session summary
  (turns, files touched, tokens, cost, duration, any hit budget) on exit.
  Slash commands bring scan mode and fix mode in without leaving the
  session: `/scan [path]` (merged into `findings.json` rather than
  overwriting it — see `merge_findings`), `/scan-fix <report> <id>` (the
  same `fix_finding` engine, this session's own approval prompt), and
  `/scan-verify <report> <id>` (recheck a finding you fixed by hand, and
  mark it resolved if it actually is). The one mode that can be steered
  mid-task, unlike `do`/`scan`/`fix`'s fire-and-forget nature: type a new
  message and press Enter while a turn is actively running to interrupt
  and redirect it — it stops at the next safe point (never mid-tool-call)
  via `Agent.run_turn`/`resume_turn`'s new `cancel_check`, fed by one
  background thread that owns stdin for the whole session so a line can
  be noticed while a turn is still running, not just between turns.
  → [`docs/chat-mode.md`](docs/chat-mode.md)
- **MCP integration** — `--mcp-config <file>` on `compy do`, `compy fix`,
  and `compy chat`: connects external
  [MCP](https://modelcontextprotocol.io) servers' tools onto the same
  `ToolRegistry` this repository's own tools use — namespaced
  (`mcp__<server>__<tool>`), approval-gated by default (independent of
  each mode's own file-edit autonomy flag, a separate trust decision),
  and replay-safe with zero special-casing anywhere in the agent loop. A
  background-thread sync/async bridge lets a plain synchronous tool
  function be what's actually registered, in a framework that's
  otherwise synchronous end to end. Each mode resolves a gated MCP call
  differently: chat prompts a real human, fix applies its usual
  one-approval-per-finding limit, and task mode (unattended) resolves by
  a blanket `--yes`-or-deny policy since there's nobody to ask.
  → [`docs/mcp.md`](docs/mcp.md)
- **Project memory** — a checked-in `COMPY.md` file, read into `compy
  do`/`compy fix`/`compy chat`'s system prompt on every run, closing the
  cold-start gap: a convention recorded once (the real test command, a
  file to never touch, why some pattern that looks like a bug isn't) is
  there again next time, for every mode. Appended to only on explicit
  request — `/remember <note>` inside `compy chat` (takes effect on that
  same session's very next turn), or `compy remember "<note>"` from the
  CLI — never by the model deciding for itself what's worth remembering,
  the same shape Claude Code's own `CLAUDE.md`-plus-`#` convention has.
  Not wired into `compy scan`, whose per-file nodes demand a strict
  JSON-only output free-form project prose would risk breaking.
  → [`docs/memory.md`](docs/memory.md)

## Documentation

Full capability reference, one page per module, with runnable snippets
verified against the actual code: **[`docs/`](docs/README.md)**.

For complete, working programs rather than snippets — a 3-node research
pipeline and an approval-gated pipeline with pause/resume — see
[`examples/`](examples/README.md).

## Build sequence

This repository is being built up in ordered steps, each with its own
tests as the checkpoint before the next step depends on it:

- **Step 0 — Audit.** Done, against the upstream agentmeshai repo
  (see its `AUDIT.md`).
- **Step 1 — File-editing tools.** Done — `read_file`, `write_file`,
  `apply_patch`, `run_command`.
- **Step 2 — Context optimizer.** Done — wired into the agent loop as a
  toggleable, replay-safe pass-through layer for tool results, vendored
  from the upstream [CompactAI](https://github.com/SuhaibHasan/CompactAI)
  repo. Manual real-API benchmark run (see [`eval/README.md`](eval/README.md)):
  94.9% fewer tokens, 88.9% lower cost, same outcome — read that file's
  caveats before citing the number, it's one run, not a validated
  benchmark.
- **Step 3 — Model router.** Done — config-driven default model and
  enabled providers, a per-run manual override
  (`AgentConfig.model_override`), and a hard refusal for non-US-hosted
  providers without opt-in. Anthropic and OpenAI-compatible adapters
  (real request/response translation, unit-tested against a fake
  transport — no real OpenAI/DeepSeek key available to verify against
  the actual services yet).
- **Step 4 — Coding agent: task mode.** Done — `compy do "<task>"`,
  a sane default budget (`$2.00` / 30 steps / 10 minutes, overridable),
  Step 1's tools wired through Step 2's optimizer (on by default for this
  CLI) and Step 3's router (opt-in via `--router-settings`), and a
  completion summary (files changed, commands run, tokens, estimated
  cost) that reports a hit budget plainly rather than continuing past it.
- **Step 5 — Coding agent: scan mode.** Done — `compy scan [path]`, a
  hand-wired scan/aggregate/report task graph over `Orchestrator`
  (parallel scan nodes, read-only by construction), Python-assigned
  finding ids, `findings.json` for a later fix step, and compression
  stats reported first and prominently in the CLI output.
- **Step 6 — Coding agent: fix flow (approval-gated).** Done —
  `compy fix <finding-id>` / `compy fix --all --file <path>`, one
  finding at a time through the single-agent loop, `apply_patch` gated
  behind the framework's existing approval mechanism (no parallel
  confirmation logic), outcome (fixed/skipped/failed) computed from the
  run's own events rather than trusted from the model.
- **Step 7 — Coding agent: chat mode.** Done — `compy chat`, a persistent
  REPL built on two new `Agent` methods (`run_turn`/`resume_turn`) that
  keep the conversation in a live message list across turns rather than
  reconstructing it from a single run's events; file edits still pause on
  the same approval gate as fix mode (multiple pauses per turn allowed,
  since a human is actively present), with running token/cost totals,
  `/cost`, and a session summary on exit. This completes the build
  sequence.

## Limitations

Known and deliberate, so you can judge whether this fits:

- **Thinly exercised against the real API.** The suite's integration tests
  (`tests/test_integration.py`, opt-in via `AGENTMESHAI_INTEGRATION=1`) are
  the only ones that make real calls. Everything else runs against a fake
  client.
- **Model calls now retry transient failures** (rate limits, 5xx, connection/
  timeout errors) with exponential backoff, `SafeToolExecutor`-style,
  logged per attempt as `LLM_CALL_RETRY` — configurable via `Agent`'s
  `llm_max_retries`/`llm_backoff_base_seconds`. A misconfiguration (bad
  request, missing credentials, a router refusal) is never retried, and
  once retries are exhausted the run still ends `FAILED` exactly as
  before. See [`docs/agent.md`](docs/agent.md).
- **Streaming exists only on the direct Anthropic path** (`Agent`'s
  `stream_callback`, on by default in `compy chat` via `--stream`).
  `task`/`scan`/`fix` mode don't wire it in (no live UI to stream to), and
  it silently does nothing once a router is configured — no
  `ProviderAdapter` has a streaming counterpart to `.call()`. A
  non-streaming call is still bounded by the non-streaming timeout.
- **`ApprovalManager` is in-memory by default, but can now persist.**
  Pass `db_path` to back it with a SQLite file: every request and
  decision is written through, and a manager constructed later (a
  restarted process, or a separate one resolving what the first
  requested) loads every row back before its constructor returns. Still
  one SQLite file, not a distributed queue — fine for one reviewer or a
  small team, not a substitute for a message queue at real concurrency.
  See [`docs/guardrails.md`](docs/guardrails.md#persisting-across-a-restart-db_path).
  (No CLI command in this repo constructs an `ApprovalManager` yet —
  `compy chat`/`compy fix` resolve approvals synchronously in-process via
  `Agent.resume()`/`resume_turn()` directly; this is a library-level
  capability for an async approval workflow built on top.)
- **Budget ceilings bound new work, not work in flight.** A concurrent wave
  can overshoot by up to the cost of the calls already running.
- **No async.** Concurrency is threads.
- **Cost figures are list-price estimates**, not billed amounts.
- **`run_command` sandboxes by working directory only, by default** — it
  is not a container or chroot, so a command naming an absolute path
  outside the project root is not blocked at the tool layer unless you
  opt in. `--confine-command-paths` (`compy do`/`compy fix`/`compy chat`)
  adds a check: every path-shaped argument, including the command name
  itself, must resolve inside the project root, or the call is refused
  before it ever runs. Off by default, and a heuristic — it can reject a
  legitimate absolute path along with a malicious one, and doesn't parse
  a path embedded in a single `--flag=/some/path` token. See
  [`docs/tools.md`](docs/tools.md#run_commandcmd-timeoutnone).
- **The tool result cache is not invalidation-aware of file-editing tools.**
  A `read_file` or `run_command` call is cached by name and arguments like
  any other tool; if the same call is made again with identical arguments
  after the file (or command's effect on disk) changed between calls, the
  cached result — not the current state — is what's returned. `apply_patch`
  and `write_file` don't rely on the cache to detect this (their own
  hash-based conflict check is independent of it), but a repeated
  `read_file` on the same path could still serve stale content within the
  cache's TTL.
- **The context optimizer's dependencies are not lazy.** `agent.py` imports
  `context_optimizer` at module load time (for cache-control placement,
  used regardless of whether a run configures a `ContextOptimizer`), so
  `tiktoken`, `pydantic`, and `rapidfuzz` are required just to import
  `agentmeshai.agent` — unlike the Anthropic client, which is constructed
  lazily so importing the module never needs credentials.
- **Replaying a run recorded with the optimizer on requires configuring
  one for the replay too** (any `ContextOptimizer`, its `client`/`metrics_path`
  don't need to match). Recorded compression events are looked up only
  when `Agent.context_optimizer` is set; see
  [`docs/context-optimizer.md`](docs/context-optimizer.md) for what
  happens on a mismatch in either direction.
- **`OpenAICompatibleAdapter` (the router's OpenAI/DeepSeek adapter) has
  never made a real network call.** Its wire-format translation is
  unit-tested against canned request/response shapes and a fake HTTP
  transport, not against the actual OpenAI or DeepSeek services — no key
  for either was available to verify against. Treat it as unverified
  against real-world API responses until it has been.
- **No cross-provider retry or fallback in the router.** A failed call to
  one provider is not automatically retried against another — that would
  silently change which provider "the router chose" without saying so.
- **With a router configured, `AgentConfig.model` is ignored entirely** —
  only the router's own default and `AgentConfig.model_override` decide
  the model. Easy to miss if a caller expects `config.model` to still
  matter once routing is turned on; see [`docs/router.md`](docs/router.md).
- **`event_log.DEFAULT_PRICING`'s OpenAI/DeepSeek/Gemini/Groq entries are
  approximate public list prices, not verified against any of those
  providers' current pricing pages** (one Groq entry, `llama-3.3-70b-
  versatile`, is a last-known rate for a model Groq moved to
  enterprise-only pricing in August 2026). Added so task mode's cost
  estimate doesn't simply crash (`UnknownModelError`) the first time a
  router is pointed at one of those models; a model routed to that isn't
  in this table still does raise rather than silently reporting a wrong
  cost.
- **`compy do` defaults `--optimize` to on** — a CLI-level product
  default, not a change to the framework's own neutrality (`Agent`'s own
  `context_optimizer` constructor argument still defaults to `None`/off).
  `--no-optimize` opts back out per invocation.
- **Scan mode is LLM judgment, not static analysis.** It reports what
  the model notices when asked to review a file — real and useful, but
  neither exhaustive nor sound the way a linter or SAST tool would be.
- **The optimizer's built-in compressors don't know source code.** They
  recognize `pytest`/`stacktrace`-shaped text; a scanned source file
  almost always classifies as `"unknown"` and only actually compresses
  if the optimizer has an LLM-fallback `client` configured — otherwise
  it's counted (correctly, as "0% reduction") but not shrunk. See
  [`docs/scan-mode.md`](docs/scan-mode.md).
- **A scan's report-node prose can cosmetically differ from
  `findings.json`'s ids.** Ids in `findings.json` are reassigned by
  Python after the aggregate node runs, for consistency even if the
  model's own ids were malformed; the report node's prose reflects
  whatever ids the aggregate node itself wrote. `findings.json` is
  always the authoritative machine-readable output.
- **Fix mode allows exactly one approval decision per finding.** If the
  model proposes a second patch after the first decision (approved or
  rejected), that's reported `failed` rather than prompting again —
  keeps the interactive flow bounded, but a finding that genuinely needs
  iteration isn't handled by one `compy fix` invocation.
- **`compy fix --yes` auto-approves every patch without prompting.** A
  real escape hatch for scripting, not a safe default — it bypasses the
  entire point of this build step (human review of the exact diff
  before it applies) and nothing stops it from being used on every
  finding. Off by default; use deliberately.
- **`compy fix --open-pr` requires a clean working tree up front, and
  has no `/scan-fix` (chat) equivalent.** A dirty tree is refused
  outright rather than guessed about — it only ever stages the exact
  files it fixes. "One branch/PR for the whole run" doesn't map cleanly
  onto `/scan-fix`'s one-finding-at-a-time, inside-an-already-open-
  session shape, so it's `compy fix`'s own CLI flag only. An abandoned
  branch (a run that fixed nothing) is left behind locally rather than
  deleted — harmless, since nothing was ever pushed to it.
- **`COMPY.md` is one flat, unstructured file — no sectioning, no
  per-note removal short of hand-editing it, and it isn't wired into
  `compy scan`** (whose per-file nodes demand a strict JSON-only output
  that free-form project prose would risk breaking). A note recorded
  during one `compy do`/`compy fix` run only ever helps a *later*
  invocation — there's no mid-run equivalent of `compy chat`'s live
  system-prompt rebuild for a one-shot run. See
  [`docs/memory.md`](docs/memory.md#known-limitations).
- **`compy do --plan` has no CLI flag for its own budget, no chat-mode
  equivalent, and no "edit the plan" — approve or reject only.** The
  planning call's small, fixed budget ($0.50 / 10 steps / 120 seconds)
  can be too little for a genuinely large project to explore; there's
  no `/plan` slash command in `compy chat` (same scope boundary
  `--open-pr` drew against `/scan-fix`); and redirecting a rejected plan
  means asking again, not amending it in place — the same shape every
  other approval gate in this codebase has. See
  [`docs/task-mode.md`](docs/task-mode.md#known-limitations).
- **`run_turn`/`resume_turn` (chat mode's engine) support no replay.**
  There is no `replay_from` for either — a chat session's later turns
  aren't a fixed, reproducible script the way a `run()`'s single goal is,
  so nothing in a chat session can be deterministically replayed the way
  [`docs/agent.md`](docs/agent.md#replay)'s `run()` can.
  `resume_turn` also only resumes in-process, from the live message list
  held in memory — unlike `resume()`, it cannot pick a paused turn back up
  from a different process via the event log.
- **Chat mode now enforces session-wide budget ceilings on top of the
  per-turn ones** (`--session-max-cost`/`--session-max-turns`/
  `--session-max-wall-clock`, default $20 / 200 turns / 4 hours) —
  checked against the session's cumulative totals before every new turn,
  reusing the same `BudgetGuard` a single run's own ceilings go through.
  Once reached, the session refuses every further turn and reports why,
  in the same summary a session that ended normally prints. See
  [`docs/chat-mode.md`](docs/chat-mode.md).
- **`compy chat --auto-approve` is the same trade-off as `compy fix --yes`**
  — a real escape hatch, not a safe default, and it applies for the whole
  session rather than one call.
- **A chat-mode slash command's result never joins the ongoing
  conversation.** `/scan`, `/scan-fix`, and `/scan-verify` print to the
  terminal and update `findings.json` on disk, but nothing about them is
  added to the session's own message history — a later turn has no idea
  a scan ran or a finding got fixed unless you say so yourself.
- **`merge_findings`' cross-run matching is a similarity heuristic, not
  a guarantee** — same file, similar-enough description
  (`rapidfuzz.fuzz.token_set_ratio`) counts as "the same finding
  recurring." There's no stable content hash or line-level tracking
  underneath it, so a false merge or a spurious new id is possible in
  principle, especially across two independently-worded findings for
  genuinely different issues in the same file.
- **`web_fetch` is not gated behind approval by default** — the same
  posture as `run_command`, which can already reach the network today
  (`curl ...`), so this isn't a new capability class. Its SSRF guard
  (only http/https, only a host that resolves to a public address,
  re-checked on every redirect hop) is a hostname check made before
  connecting, not a pinned-address one — DNS changing between the check
  and the actual connection is a real, if narrow, TOCTOU gap. Not
  wired into `compy scan`'s own read-only registry, unlike
  `glob_files`/`search_text` — a deliberate scope boundary, not an
  oversight.
- **`read_image` checks file size (5MB default), not pixel dimensions.**
  The Messages API's hard ceiling is 8000x8000px regardless of file
  size (everything smaller is downscaled automatically); checking that
  ahead of time would need an image-parsing dependency this tool
  deliberately doesn't add. Negligible in practice — an ordinary
  screenshot or diagram is nowhere near that resolution.
- **Mid-run interruption (`compy chat`) is type + Enter, not an instant
  keypress** — no raw-terminal ESC handling, so a redirect only takes
  effect once you finish typing it and press Enter, and only ever
  between steps (after whichever tool call is in flight finishes),
  never mid-tool-call. `compy do`/`compy scan`/`compy fix` stay
  fire-and-forget; this exists in chat mode only.
- **MCP integration is wired into `compy do`, `compy fix`, and
  `compy chat`** — not `compy scan`, whose nodes are deliberately
  read-only by construction. Task mode's resolution policy is blanket,
  not per-tool: `--yes` approves (or, off, denies) *every* gated call an
  unattended run makes, with no way to trust one server but not another
  for a single invocation short of marking it `trusted` in the config.
  Only the stdio transport is supported — no remote HTTP/SSE MCP server
  yet. See [`docs/mcp.md`](docs/mcp.md) for the rest (namespacing, the
  trust model, non-text content becoming a placeholder string, one call
  at a time per server connection).
- **Git tools are auto-detected, not opt-in like MCP** — registered
  whenever `--project-root` is actually a git repository, with no flag
  to turn them on or off; `open_pull_request` further requires the `gh`
  CLI and a GitHub-style `origin` remote. There's no `--force` push and
  no merge/rebase/stash tooling — the everyday stage/commit/branch/push/
  PR loop only, not conflict resolution or history rewriting; a merge
  conflict still has to go through `run_command`. `open_pull_request`
  doesn't review, merge, or watch the PR it opens — just `gh pr create`
  and the URL back. See [`docs/tools.md`](docs/tools.md#git-tools) for
  the rest (the exact tool list, what's gated, how the branch/no-commits
  parsing works).

## Installing

```bash
pip install -e ".[dev]"
```

`[dev]` includes everything needed to run the full test suite, including
the optional `mcp` extra (for [MCP integration](docs/mcp.md)). For just
the CLI, `pip install -e .`; add MCP support on its own with
`pip install -e ".[mcp]"`.

## Running tests

```bash
pytest
```
