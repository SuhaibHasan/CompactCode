# CompactCode

A coding agent, built on top of the [agentmeshai](https://github.com/SuhaibHasan/AgentMeshAI)
multi-agent orchestration framework — its event log, replay, budget
guardrails, and approval gate are inherited as-is; this repository adds the
tools and CLI surface that turn that framework into an agent you can point
at a real codebase.

**Status: early.** File-editing tools (`read_file`, `write_file`,
`apply_patch`, `run_command`) are the first layer added on top of the
framework — see [Build sequence](#build-sequence) for what's next.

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

agentmeshai keeps its dependency footprint minimal: the `anthropic` SDK
plus the Python standard library.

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
- **File-editing and shell tools** — `read_file`, `write_file`,
  `apply_patch` (hash-checked conflict detection against a unified diff),
  and `run_command` (sandboxed to the project root, timeout-enforced,
  output-truncated), registered through the same `ToolRegistry` as any
  other tool.
  → [`docs/tools.md`](docs/tools.md)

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
- **Step 2 — Context optimizer.** Not started.
- **Step 3 — Model router.** Not started.
- **Step 4-7 — Coding agent modes** (`agent do`, `agent scan`, `agent fix`,
  `agent chat`). Not started.

## Limitations

Known and deliberate, so you can judge whether this fits:

- **Thinly exercised against the real API.** The suite's integration tests
  (`tests/test_integration.py`, opt-in via `AGENTMESHAI_INTEGRATION=1`) are
  the only ones that make real calls. Everything else runs against a fake
  client.
- **No framework-level retries on model calls.** The SDK itself retries
  `429`/`5xx`/connection errors twice by default; once those are exhausted
  the whole run ends `FAILED` with no `SafeToolExecutor`-style retry+backoff
  layer of its own. Tool calls get that treatment, model calls don't.
- **No streaming**, so a single call is bounded by the non-streaming
  timeout.
- **Approvals are in-memory.** `ApprovalManager` does not survive a
  restart; production wants a database or queue behind it.
- **Budget ceilings bound new work, not work in flight.** A concurrent wave
  can overshoot by up to the cost of the calls already running.
- **No async.** Concurrency is threads.
- **Cost figures are list-price estimates**, not billed amounts.
- **`run_command` sandboxes by working directory only** — it is not a
  container or chroot, so a command naming an absolute path outside the
  project root is not blocked at the tool layer.
- **The tool result cache is not invalidation-aware of file-editing tools.**
  A `read_file` or `run_command` call is cached by name and arguments like
  any other tool; if the same call is made again with identical arguments
  after the file (or command's effect on disk) changed between calls, the
  cached result — not the current state — is what's returned. `apply_patch`
  and `write_file` don't rely on the cache to detect this (their own
  hash-based conflict check is independent of it), but a repeated
  `read_file` on the same path could still serve stale content within the
  cache's TTL.

## Installing

```bash
pip install -e ".[dev]"
```

## Running tests

```bash
pytest
```
