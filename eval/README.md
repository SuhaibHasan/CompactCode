# Agent-loop benchmark

`agent_benchmark.py` runs a real, small bug-fix task through a real
`Agent` (Step 1's file-editing/shell tools, Step 2's context optimizer)
against the live Anthropic API, twice — once with no `ContextOptimizer`,
once with one — and compares real, billed token usage and cost. An
independent `pytest` re-run (outside the agent entirely) is the source of
truth for whether each arm actually fixed the bug.

```bash
ANTHROPIC_API_KEY=sk-... python eval/agent_benchmark.py
```

The task: `agent_benchmark_project/` is a small inventory-management
module seeded with two real bugs (`apply_discount` divides by 10 instead
of 100; `average_price` has an off-by-one), with a 17-test suite, 4 of
which fail at the start.

## Results (`agent_benchmark_results.json`)

One live run each, Claude Sonnet 5, `max_steps=25`:

| | optimizer off | optimizer on |
|---|---|---|
| Outcome | bug fixed (verified independently), but hit the step ceiling before giving a final answer | bug fixed (verified independently), completed cleanly |
| Turns | 25 (ceiling) | 25 (ceiling — see caveat) |
| Input tokens | 207,929 | 7,007 |
| Output tokens | 4,635 | 3,729 |
| Total tokens | 212,564 | 10,736 |
| Cost (list price) | $0.69 | $0.08 |

**Token reduction: 94.9%. Cost reduction: 88.9%.**

## Honest caveats — read before citing this number

This is one run each, not a validated benchmark (see CompactAI's own
README for why that distinction matters — the same caution applies here).
Getting to this result took several live iterations, and what went wrong
along the way is as informative as the final number:

1. **First attempt was invalid**: `run_command`'s subprocess inherited a
   `PATH` that didn't resolve to the venv with `pytest` installed, so the
   "off" arm burned its entire step budget debugging *that* instead of
   the seeded bug. Not an optimizer effect — a benchmark-harness bug.
2. **`apply_patch`'s strict, no-fuzzy-matching diff application**
   (documented in `docs/tools.md`) turned out to matter in practice: the
   model's own line-number counting in a hand-written diff is not always
   exact, and a `PatchConflictError` costs a full turn to recover from.
   Both arms hit this at least once.
3. **Both arms, across multiple runs, showed a tendency to keep calling
   `run_command` to re-verify a result they'd already seen pass**, rather
   than concluding — burning turns on redundant (often `ToolCache`-served,
   so cheap but not free) re-checks. Tightening the goal prompt to
   explicitly forbid re-verifying after a passing result fixed this for
   the "on" arm but not reliably for the "off" arm — in the run reported
   above, "off" still exhausted its 25-step budget on 13 consecutive
   `run_command` calls after the bug was already fixed, while "on"
   finished cleanly. Across the runs made while producing this result,
   "off" reached a clean `COMPLETE` far less often than "on" did — worth
   knowing, but not something this single committed result can quantify
   rigorously on its own.

That third point is the most interesting one and the least proven: it
suggests the large, raw, repeated pytest dump sitting in context may
itself be making the model less decisive, not just costing more tokens —
but confirming that would need many more runs than one, ideally varying
the task and counting how often each arm reaches a clean `COMPLETE`
(CompactAI's own `eval/app_comparison/` used 3-12 runs per task for
exactly this reason). Reported here as an honest observation, not a
validated finding.

## Known limitation this surfaced

`ToolCache` (inherited from the framework, unrelated to the optimizer)
caches `run_command` and `read_file` by name and exact arguments. This
benchmark didn't hit *stale* cached output specifically (returncodes on
repeated calls were consistently `0`, i.e. correct), but it did show the
cache readily serving repeated identical calls back — already documented
as a known limitation in the top-level README and `docs/tools.md`; this
is the first time it's been observed causing real, measurable turn waste
in a live run rather than just a theoretical risk.
