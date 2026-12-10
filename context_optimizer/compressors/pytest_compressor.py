"""Rule-based compression for pytest console output.

Keeps: the final summary line (e.g. "2 failed, 60 passed in 4.87s"), each
failed test's name, its assertion error, and its top traceback frames, the
"short test summary info" FAILED/ERROR lines, and one instance of each
distinct warning from the warnings summary (repeated occurrences of the same
warning -- e.g. the same DeprecationWarning firing for 20 different tests --
collapse to one, via rapidfuzz similarity on the warning text).

Drops: passing-test progress output (percentage indicators, box-drawing
padding) and setup/teardown noise, when there are also failures to report --
the failure detail is what a "fix the bugs" caller needs, and a run with
real failures already has that in view. File paths, line numbers, and
assertion/warning messages are kept verbatim -- never paraphrased. Each
short-summary FAILED/ERROR line names a distinct test, so those are only
deduped on exact repeats, never fuzzy-matched -- two different failing tests
must never collapse into one just because their text is mostly the same
file-path boilerplate.

Exception: a fully-green run (zero failures) keeps every passed test's name,
not just the aggregate count. Collapsing "50 passed in 2.77s" down to that
one line seems safe -- it's not losing an error message -- but a caller that
just wrote those 50 tests itself and needs to confirm they're the ones that
ran has no way to verify that from a bare count. A real coder/tester/auditor
pipeline hit exactly this: a tester agent given only the aggregate count
after writing its own test file didn't trust the terse result, and burned
many extra turns re-running and re-inspecting output trying to see
confirmation that never came -- twice blowing through a 25-step budget
before ever reaching the auditor. Keeping the names costs some of the
compression ratio on an all-green run; losing them cost far more in wasted
turns once an agent's own trust in the result was the thing on the line.

A pytest run can also fail before it reaches a FAILURES section at all (a
collection error, e.g. a test module that raises on import): in that case
the "failure" IS a raw Python traceback. Detecting that and delegating to
compress_stacktrace keeps it from being silently discarded.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from context_optimizer.compressors.stacktrace_compressor import compress_stacktrace

_MAX_TRACEBACK_FRAMES = 3
_DEDUPE_SIMILARITY_THRESHOLD = 90

_SUMMARY_LINE_RE = re.compile(r"^=+\s*.*\b\d+\s+(failed|passed|error|skipped|warning)s?\b.*=+\s*$")
_SHORT_SUMMARY_HEADER_RE = re.compile(r"^=+\s*short test summary info\s*=+$", re.IGNORECASE)
_FAILURES_HEADER_RE = re.compile(r"^=+\s*FAILURES\s*=+$")
_WARNINGS_HEADER_RE = re.compile(r"^=+\s*warnings summary\s*=+$", re.IGNORECASE)
_DOCS_FOOTER_RE = re.compile(r"^--\s*Docs:")
_TEST_HEADER_RE = re.compile(r"^_{3,}\s*(.+?)\s*_{3,}$")
_SECTION_HEADER_RE = re.compile(r"^=+.*=+$")
_FRAME_LINE_RE = re.compile(r'^\s*(File "|[\w./\\-]+\.py:\d+:)')
_RAW_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):")
_PASSED_TEST_LINE_RE = re.compile(r"^(\S+::\S+)\s+(PASSED|XFAIL|XPASS)\b")


def _extract_summary_line(lines: list[str]) -> str | None:
    for line in reversed(lines):
        if _SUMMARY_LINE_RE.match(line.strip()):
            return line.strip()
    return None


def _extract_short_summary(lines: list[str]) -> list[str]:
    out: list[str] = []
    in_section = False
    for line in lines:
        stripped = line.strip()
        if _SHORT_SUMMARY_HEADER_RE.match(stripped):
            in_section = True
            continue
        if in_section:
            if _SECTION_HEADER_RE.match(stripped):
                break
            if stripped:
                out.append(stripped)

    # Exact-duplicate lines only -- each line names a distinct test, so
    # near-duplicates (e.g. two different files) must be kept, not merged.
    seen: set[str] = set()
    deduped: list[str] = []
    for line in out:
        if line in seen:
            continue
        seen.add(line)
        deduped.append(line)
    return deduped


def _extract_warnings(lines: list[str]) -> list[str]:
    """Return one block per distinct warning from the "warnings summary"
    section, deduping repeated occurrences of the same warning by the
    similarity of its message (ignoring the leading test-id line, which
    differs per occurrence)."""
    in_section = False
    raw_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if _WARNINGS_HEADER_RE.match(stripped):
            in_section = True
            continue
        if in_section:
            if _SECTION_HEADER_RE.match(stripped) or _DOCS_FOOTER_RE.match(stripped):
                break
            raw_lines.append(line)

    blocks: list[str] = []
    current: list[str] = []
    for line in raw_lines:
        if not line.strip():
            if current:
                blocks.append("\n".join(l.rstrip() for l in current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(l.rstrip() for l in current))

    kept: list[str] = []
    seen_messages: list[str] = []
    for block in blocks:
        block_lines = block.splitlines()
        # First line is the test id (differs per occurrence); the rest is
        # the actual warning -- that's what should drive deduping.
        message = "\n".join(block_lines[1:]) if len(block_lines) > 1 else block
        if any(fuzz.ratio(message, seen) >= _DEDUPE_SIMILARITY_THRESHOLD for seen in seen_messages):
            continue
        seen_messages.append(message)
        kept.append(block)

    return kept


def _compress_failure_block(name: str, body_lines: list[str]) -> str:
    assertion_lines = [l for l in body_lines if l.strip().startswith("E ") or l.strip() == "E"]
    frame_lines = [l for l in body_lines if _FRAME_LINE_RE.match(l) or l.strip().startswith(">")]
    kept_frames = frame_lines[:_MAX_TRACEBACK_FRAMES]

    parts = [f"FAILED: {name}"]
    parts.extend(l.rstrip() for l in assertion_lines)
    parts.extend(l.rstrip() for l in kept_frames)
    return "\n".join(parts)


def _extract_failures(lines: list[str]) -> list[str]:
    failures: list[str] = []
    in_failures_section = False
    current_name: str | None = None
    current_body: list[str] = []

    def flush():
        if current_name is not None:
            failures.append(_compress_failure_block(current_name, current_body))

    for line in lines:
        stripped = line.strip()

        if _FAILURES_HEADER_RE.match(stripped):
            in_failures_section = True
            continue

        if not in_failures_section:
            continue

        if _SECTION_HEADER_RE.match(stripped):
            # "short test summary info" or the final summary line -- section over.
            flush()
            current_name = None
            current_body = []
            in_failures_section = False
            continue

        header_match = _TEST_HEADER_RE.match(stripped)
        if header_match:
            flush()
            current_name = header_match.group(1)
            current_body = []
            continue

        if current_name is not None:
            current_body.append(line)

    flush()
    return failures


def _extract_passed_test_names(lines: list[str]) -> list[str]:
    return [
        match.group(1)
        for line in lines
        if (match := _PASSED_TEST_LINE_RE.match(line.strip()))
    ]


def compress_pytest_output(text: str) -> str:
    lines = text.splitlines()
    failures = _extract_failures(lines)

    if not failures and _RAW_TRACEBACK_RE.search(text):
        # No FAILURES section but a raw traceback is present -- most likely
        # a collection error (a test module raised on import). Delegate to
        # the stack-trace compressor over the whole text: it preserves every
        # non-frame line (headers, the summary line, short-summary ERROR
        # lines) while still collapsing long frame runs, so the actual error
        # survives instead of being silently dropped.
        return compress_stacktrace(text)

    summary_line = _extract_summary_line(lines)
    warnings = _extract_warnings(lines)
    short_summary = _extract_short_summary(lines)

    sections: list[str] = []
    if summary_line:
        sections.append(summary_line)
    if failures:
        sections.append("\n\n".join(failures))
    else:
        # Fully green (or xfail/xpass only): the aggregate count alone isn't
        # enough for a caller that needs to verify which specific tests ran
        # (e.g. its own just-written suite) -- see the module docstring.
        passed_names = _extract_passed_test_names(lines)
        if passed_names:
            sections.append("\n".join(passed_names))
    if warnings:
        sections.append("\n\n".join(warnings))
    if short_summary:
        sections.append("\n".join(short_summary))

    if not sections:
        # Nothing recognizable was extracted -- return the original rather
        # than silently dropping information we don't understand.
        return text

    return "\n\n".join(sections)
