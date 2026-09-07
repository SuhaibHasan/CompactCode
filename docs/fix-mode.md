# Fix mode — `agentmeshai.fix_mode`

`compy fix <finding-id>` / `compy fix --all --file <path>` — applies a
scan finding's fix, but only after a human approves the exact diff. This
is [`agent.md`](agent.md)'s single-agent loop again, the same engine
[`task-mode.md`](task-mode.md) uses, one finding at a time, with
`apply_patch` marked in `AgentConfig.requires_approval_for`. Fix mode
builds no confirmation mechanism of its own — it pauses and resumes
through the framework's existing approval gate ([`guardrails.md`](guardrails.md)),
exactly as designed.

## The flow, per finding

1. Read the finding from `findings.json` ([`scan-mode.md`](scan-mode.md)'s
   output).
2. Run an `Agent` with `read_file`/`write_file`/`apply_patch`/`glob_files`/`search_text`/`run_command`,
   `apply_patch` gated behind approval, goal built from the finding's own
   description and suggested fix.
3. The run pauses the moment the model proposes a patch
   (`RunStatus.WAITING_APPROVAL`) — before it is ever applied.
4. `fix_finding` reads the pending patch's diff, path, and the model's
   own co-occurring reasoning text straight off the paused run's event
   log, and calls `approve_fn(finding, PendingPatch)`.
5. `Agent.resume(state, approved=...)` — on approval, the patch is
   applied for real and the model can continue (typically running tests
   with `run_command`); on rejection, the framework feeds back a denial
   and nothing is modified. Exactly one approval decision per finding —
   if the model somehow proposes a second patch after the first
   decision, that's reported as `failed`, not another prompt.

## Usage

```bash
compy scan ./myproject                    # produces findings.json
compy fix F3 --project-root ./myproject   # or: compy fix --all --file auth.py
```

```
--- Proposed patch for finding F3 (critical) ---
Finding: Hardcoded API key.
File: auth.py
Reasoning: The key should come from the environment, not source.
Diff:
--- auth.py
+++ auth.py
@@ -1,2 +1,2 @@
-API_KEY = "sk-hardcoded-123"
+API_KEY = os.environ["API_KEY"]
Approve this patch? [y/N]: y

Fixed: 1, Skipped: 0, Failed: 0

[FIXED] F3: Applied the fix and confirmed tests still pass.
```

`--yes` auto-approves every patch without prompting — an escape hatch
for scripting, off by default since it defeats the point of the approval
gate; use it deliberately, not as a habit.

## Outcomes

Each finding ends in exactly one of three states, computed from the
run's own events — never just the model's self-report:

- **`fixed`** — approved, the patch applied cleanly (no error from
  `apply_patch`), and no `run_command` issued afterward returned a
  nonzero exit code.
- **`skipped`** — rejected. Nothing was modified; the framework's
  approval gate guarantees this (a denied call is never executed).
- **`failed`** — covers every other case: a patch conflict (`apply_patch`
  itself erred — stale hash, bad hunk), a test that failed after the fix
  was applied, the model never proposing a patch at all, or the run
  ending some other way (a second approval request, a budget ceiling, an
  ordinary failure).

## Flags

| Flag | Default | What it does |
|---|---|---|
| `finding_id` | — | Fix this one finding by id. |
| `--all` | off | Fix every matching finding instead of just one. |
| `--file PATH` | — | With `--all`, restrict to one file's findings. |
| `--findings-json PATH` | `findings.json` | Where to read findings from. |
| `--project-root` | `.` | Sandbox root for the file-editing/shell tools. |
| `--yes` | off | Auto-approve every patch — see above. |
| `--max-cost`, `--max-steps`, `--max-wall-clock` | `1.0` / `10` / `180` | Per-finding budget ceilings (not a total across all findings). |
| `--confine-command-paths` | off | Refuse a `run_command` call whose arguments (including the command name) resolve outside `--project-root`. See [`task-mode.md`](task-mode.md#flags). |
| `--model`, `--router-settings`, `--optimize`/`--no-optimize`, `--event-log`, `--metrics` | same as `compy do` | See [`task-mode.md`](task-mode.md) — identical semantics, shared flag-building code. |

## Known limitations

- **Exactly one approval per finding.** If the model proposes a second
  patch after the first decision (approved or rejected), fix mode does
  not prompt again — that finding is reported `failed` rather than
  opening a second round. Keeps the interactive flow bounded and
  predictable; a finding that genuinely needs iteration isn't handled in
  one `compy fix` invocation.
- **`--yes` is a real escape hatch, not a safe default.** It exists for
  scripting/CI, and bypasses the entire point of this build step (human
  review of the exact diff before it applies). Nothing in fix mode stops
  you from using it on every finding; that's a deliberate choice you
  make, not one this tool nudges you toward.
- **Findings are processed sequentially, one independent `Agent` run at
  a time** — no task graph here (unlike scan mode), since applying
  patches to possibly-overlapping files concurrently would be its own
  hazard, not a performance win worth the risk.
- **The reasoning shown alongside a diff depends on the model actually
  including text in the same turn as its `apply_patch` call.** The
  system prompt asks for this explicitly, but a model that calls
  `apply_patch` with no accompanying text will show an empty reasoning
  line — not a bug, just nothing to show.
