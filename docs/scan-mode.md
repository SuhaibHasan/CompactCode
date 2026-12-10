# Scan mode — `agentmeshai.scan_mode`

`compy scan [path]` — a code review over an entire directory, using
[`Orchestrator`](orchestrator.md)'s task graph instead of the single-agent
loop [`task-mode.md`](task-mode.md) uses. Reviewing N independent files is
genuinely parallel work, which is exactly what an `Orchestrator` is for;
task mode's single-agent loop isn't.

## The graph

Hand-wired in Python (`run_scan`), not decided by the model:

```
scan_0 (file A) ─┐
scan_1 (file B) ─┼──▶ aggregate ──▶ report
scan_2 (file C) ─┘
```

- One **scan** node per discovered file, independent — they run
  concurrently. Each is given only read-only tools — `read_file`,
  `glob_files`, `search_text` — sandboxed to the scanned directory;
  `write_file`/`apply_patch`/`run_command` are never even registered for
  these nodes, so the model cannot modify anything even if it tried.
  `glob_files`/`search_text` are there so a node can check something
  elsewhere (e.g. whether a secret shows up in other files, or how a
  function is used) before deciding on a finding, without that ability
  ever crossing into a tool that could mutate anything. Each responds
  with a JSON array of findings for its one file.
- One **aggregate** node, depending on every scan node, interpolating
  each one's raw JSON output (`{scan_0.output}`, `{scan_1.output}`, ...)
  and merging/deduplicating them into one JSON array. It is given no
  tools at all — pure text-in, text-out.
- One **report** node, depending on aggregate, rendering that merged
  array as a human-readable, severity-grouped terminal report. Also no
  tools.

Finding ids (`F1`, `F2`, ...) are assigned by **Python**, after parsing
the aggregate node's output — never trusted from the model, so
`findings.json` is always internally consistent even if the model's own
id (asked for in its system prompt, mostly so the report node has
something stable to reference) was missing, duplicated, or malformed.
One consequence: the **report** node's prose reflects whatever ids the
aggregate node itself produced, which in rare cases can differ cosmetically
from the Python-assigned ids in `findings.json` — the machine-readable
file is always correct; the human-readable prose is usually right and,
when it isn't, only in a rounding-error way (see Limitations).

## Usage

```bash
compy scan ./myproject --pattern "**/*.py" --max-files 20
```

```
=== Context compression ===
Tokens before compression: 8420
Tokens after compression:  2103
Reduction: 75.0%

Status: COMPLETE
Scanned 6 file(s).
Found 4 issue(s): 1 critical, 1 high, 2 low.

Critical:
  F3 auth.py:42-44 Hardcoded API key.
    Fix: load it from an environment variable.
...

Tokens used: 9877 in / 1204 out / 11081 total
Estimated cost: $0.0479

Wrote 4 finding(s) to findings.json
```

Compression stats are printed first and prominently — scan is the
highest-token-volume mode (every file's full content flows through the
model), so knowing what the optimizer bought you matters more here than
anywhere else in this repo.

## `findings.json`

```json
[
  {
    "id": "F1",
    "file": "auth.py",
    "line_range": [42, 44],
    "severity": "critical",
    "description": "Hardcoded API key.",
    "suggested_fix": "Load it from an environment variable.",
    "status": "open"
  }
]
```

This is the machine-readable contract a later build step (`compy fix`)
reads findings from. Scan mode never applies a suggested fix itself —
only reports it. `status` is `"open"` on every finding a fresh scan
produces; only `merge_findings` (an old `"fixed"` finding not
rediscovered stays `"fixed"`) and the `compy fix`/`/scan-fix`/
`/scan-verify` flows (see [`fix-mode.md`](fix-mode.md),
[`chat-mode.md`](chat-mode.md#slash-commands)) ever write `"fixed"`. An
older `findings.json` written before this field existed still loads
correctly — `Finding.status` defaults to `"open"`.

## Re-scanning the same report: `merge_findings`

Running `compy scan`/`/scan` a second time against a report that already
exists merges into it rather than overwriting it — `merge_findings(old,
new)` matches each fresh finding against the old ones on the same file,
by how similar its description is (`rapidfuzz.fuzz.token_set_ratio`,
tolerant of the model wording the same issue differently between runs):

- A fresh finding matching an old **`"fixed"`** one: the issue has
  recurred (or the fix didn't stick) — reopened (`"open"`), but keeping
  the *old* finding's id, not a new one.
- A fresh finding matching an old **`"open"`** one: same issue, same id,
  content (severity/description/suggested_fix) refreshed from the new
  run.
- An old finding with **no match** this round is kept completely
  unchanged, `"fixed"` or `"open"` alike — a rescan is additive, never a
  silent close. The model not redetecting an `"open"` finding this time
  doesn't mean it was fixed (that's what `/scan-verify` is for, an
  explicit, targeted check); losing a `"fixed"` finding's history just
  because it's no longer flagged would erase a real record for no
  reason.
- A fresh finding matching nothing old is genuinely new, and gets the
  next id number not already in use (never a reused one, even if a
  filtered-down list currently has a gap).

`compy scan --findings-json PATH` merges into `PATH` if it already
exists (skipped — writes the fresh result directly — on a first run);
`/scan` inside chat always merges into `<project-root>/findings.json`
specifically (see [`chat-mode.md`](chat-mode.md#slash-commands)).

## `verify_finding` — rechecking one finding on its own

For a finding fixed by hand, outside `compy fix`/`/scan-fix`'s own
approval flow — there is no run of ours that already knows the outcome.
`verify_finding(finding, project_root, ...)` re-derives one: a single
read-only agent run (the same tool shape one scan node itself gets),
asked to decide whether the finding's issue still exists in the file's
current content. Cheap and targeted compared to re-running `run_scan`
over the whole project just to recheck one finding.

Returns `(still_present, explanation)` — an inconclusive run (anything
short of a clean completion with a parseable verdict) reports
`(True, ...)`: never silently treated as fixed just because the check
itself didn't finish cleanly. `/scan-verify` is the CLI surface for
this — see [`chat-mode.md`](chat-mode.md#slash-commands).

## Flags

| Flag | Default | What it does |
|---|---|---|
| `path` | `.` | Directory to scan. |
| `--pattern` | `**/*.py` | Glob selecting which files become scan nodes. |
| `--max-files` | `20` | Cap on scan nodes — one node per file, so this bounds cost. |
| `--max-cost` | `3.0` (USD) | Orchestration-level budget ceiling, on top of each node's own small one. |
| `--findings-json` | `findings.json` | Where to write the machine-readable output. |
| `--model`, `--router-settings`, `--optimize`/`--no-optimize`, `--event-log`, `--metrics` | same as `compy do` | See [`task-mode.md`](task-mode.md) — identical semantics, shared flag-building code. |

## Known limitations

- **Scan mode is entirely LLM-driven, not static analysis.** It finds
  what the model notices when asked to review each file — real,
  useful, and not exhaustive or sound the way a linter/SAST tool would
  be. Treat findings as a first pass, not a compliance report.
- **The optimizer's built-in compressors are pytest/stacktrace-shaped,
  not source-code-shaped.** Most files a scan reads will classify as
  `"unknown"` (see [`context-optimizer.md`](context-optimizer.md)) and
  only compress if a `client` is configured for the LLM-fallback path —
  otherwise they pass through untouched, still correctly counted (as
  "0% reduction") in the compression stats, just not actually shrunk.
- **Report-node prose can cosmetically drift from `findings.json`'s
  ids.** Both are derived from the aggregate node's output, but
  `findings.json`'s ids are reassigned by Python while the report node's
  prose uses whatever ids the aggregate node itself wrote. `findings.json`
  is the authoritative machine-readable output regardless.
- **A node whose output isn't valid JSON is skipped, not fatal.** Its id
  appears in `parse_errors` and its findings are simply absent from the
  result — surfaced as a warning in the CLI output, not a crash.
- **No incremental/diff-aware scanning.** Every matching file is a fresh
  node every run, at full cost — `merge_findings` only makes *re-running
  a scan and folding it into an existing report* cheap to reason about,
  not the scan itself; there's no cache of "this file hasn't changed
  since the last scan," so re-scanning a huge project stays as expensive
  as scanning it the first time.
- **`merge_findings`' matching is a heuristic, not a guarantee.** A
  description similarity threshold on the same file can, in principle,
  match two genuinely different findings (a false merge) or miss that
  two differently-worded findings are the same issue (a spurious new
  id) — the model's own wording is the only signal available across
  independent runs; there's no stable content hash or line-level tracking
  underneath it.
