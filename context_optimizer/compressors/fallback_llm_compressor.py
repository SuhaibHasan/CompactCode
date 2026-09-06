"""Fallback compressor for tool_result blocks that don't classify as pytest
output or a stack trace. Calls a small, cheap Claude model with a strict
extraction prompt instead of applying rule-based heuristics.

This is the fallback path only -- it must never be the default for blocks
that classify as "pytest" or "stacktrace"; those go through the rule-based
compressors instead.
"""
from __future__ import annotations

import anthropic

_FALLBACK_MODEL = "claude-haiku-4-5-20251001"

_SYSTEM_PROMPT = (
    "You compress tool output for a coding agent that will use it to decide "
    "whether an action succeeded. Any line that itself states a definitive "
    "outcome -- for example one containing 'Successfully installed', "
    "'Successfully built', 'Successfully uninstalled', 'ERROR:', 'error:', "
    "'FAILED', 'Failed', or a Traceback header -- is the ground truth for "
    "what happened. Reproduce each such line's FULL TEXT VERBATIM, character "
    "for character, exactly where it appears in the log -- never paraphrase "
    "it, reword it, or replace it with a summary like 'installed "
    "successfully'. The exact wording of that line, and the exact set of "
    "names and versions it lists, is the evidence a downstream reader needs "
    "in order to trust the outcome; collapsing it into a paraphrase destroys "
    "that evidence even if the same names appear elsewhere. Also preserve "
    "VERBATIM every error message, file path, line number, and identifier "
    "(function, class, or variable name) anywhere else in the text.\n\n"
    "Then, for any package/dependency name with a version number that is NOT "
    "already covered by one of the verbatim outcome lines above (for example "
    "one only ever mentioned in a 'Downloading ...' progress line, with no "
    "corresponding install-outcome line), list it once as name-version so no "
    "detail is silently dropped -- do not sample a few and write 'and "
    "others' or similar.\n\n"
    "Finally, summarize whatever text remains (progress bars, download-speed "
    "lines, generic framing text) in a single sentence, separate from "
    "everything above.\n\n"
    "Do not paraphrase or alter any preserved outcome line, error message, "
    "file path, line number, or name/version pair. Output only the "
    "compressed result -- no preamble, no commentary."
)


def compress_via_llm(text: str, client: "anthropic.Anthropic") -> str:
    response = client.messages.create(
        model=_FALLBACK_MODEL,
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
    )
    return "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
