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
    "suggested_fix": "Load it from an environment variable."
  }
]
```

This is the machine-readable contract a later build step (`compy fix`)
reads findings from. Scan mode never applies a suggested fix itself —
only reports it.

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
  node every run; there's no cache of "this file hasn't changed since
  the last scan."
