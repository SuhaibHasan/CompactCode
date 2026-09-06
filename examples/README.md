# Examples

Runnable, unmodified-from-what-you'd-actually-write code. Each needs
`ANTHROPIC_API_KEY` set to make real calls:

- **`research_pipeline.py`** — a 3-node DAG (`research -> analyze -> write`),
  the core multi-agent orchestration pattern. Shows tool registration,
  per-node `AgentConfig`, `{node_id.output}` placeholder interpolation, a
  global `BudgetGuard` on top of each agent's own, and a shared event log.

- **`approval_gated_pipeline.py`** — a single agent whose tool is gated
  behind human approval: `orchestrator.run()` pauses with
  `WAITING_APPROVAL` rather than executing or deadlocking, and
  `orchestrator.resume()` continues it after a decision, rebuilding the
  conversation from the event log rather than from memory.

Both were verified against the real code path (`Orchestrator.run` /
`Agent.run`, unmodified) using a scripted fake client before being
committed — swap that fake for a real API key and nothing else changes.
