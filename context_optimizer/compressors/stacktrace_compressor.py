"""Rule-based compression for exception stack traces (Python tracebacks and
Node-style JS traces).

Walks the text in order, collapsing each contiguous run of traceback frames
down to its outermost + innermost frames (behind a "[N frames omitted]"
marker) while keeping every non-frame line -- headers, exception messages,
and chain connectors like "During handling of the above exception..." --
untouched and in place. Frame file paths and line numbers are kept verbatim.
Working run-by-run (rather than collapsing all frames in the text as one
group) is what keeps chained/multi-traceback text intact: each exception's
message and the connector between them survive, not just the first and last
line of the whole block.
"""
from __future__ import annotations

import re

_KEEP_OUTER_FRAMES = 2
_KEEP_INNER_FRAMES = 3

_PY_FRAME_RE = re.compile(r'^\s*File "[^"]+", line \d+.*$')
_PY_SOURCE_LINE_RE = re.compile(r'^\s{2,}\S.*$')
_JS_FRAME_RE = re.compile(r'^\s*at\s+\S+.*$')


def _is_frame_start(line: str) -> bool:
    return bool(_PY_FRAME_RE.match(line) or _JS_FRAME_RE.match(line))


def _collapse_frame_run(frames: list[str]) -> list[str]:
    total = len(frames)
    if total <= _KEEP_OUTER_FRAMES + _KEEP_INNER_FRAMES:
        return frames
    outer = frames[:_KEEP_OUTER_FRAMES]
    inner = frames[-_KEEP_INNER_FRAMES:]
    omitted = total - _KEEP_OUTER_FRAMES - _KEEP_INNER_FRAMES
    return outer + [f"[{omitted} frames omitted]"] + inner


def compress_stacktrace(text: str) -> str:
    lines = text.splitlines()
    output: list[str] = []
    frame_run: list[str] = []

    def flush_run() -> None:
        if frame_run:
            output.extend(_collapse_frame_run(frame_run.copy()))
            frame_run.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if _PY_FRAME_RE.match(line):
            frame = line
            if (
                i + 1 < len(lines)
                and _PY_SOURCE_LINE_RE.match(lines[i + 1])
                and not _is_frame_start(lines[i + 1])
            ):
                frame += "\n" + lines[i + 1]
                i += 1
            frame_run.append(frame)
        elif _JS_FRAME_RE.match(line):
            frame_run.append(line)
        else:
            flush_run()
            stripped = line.strip()
            if stripped:
                output.append(stripped)
        i += 1
    flush_run()

    if not output:
        return text

    return "\n".join(output)
