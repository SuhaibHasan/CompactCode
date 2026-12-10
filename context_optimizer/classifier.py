"""Classifies tool_result text as pytest output, a stack trace, or unknown,
and counts tokens.

Token counting uses tiktoken's cl100k_base encoding as an approximation --
Anthropic does not publish a public tokenizer, so counts here will differ
somewhat (usually within ~10-20%) from what the Claude API actually bills.
Good enough to decide whether a block crosses the compression threshold and
to measure relative before/after reduction.
"""
from __future__ import annotations

import re

import tiktoken
from pydantic import BaseModel

COMPRESSION_THRESHOLD_TOKENS = 500

_ENCODING = None
_ENCODING_LOAD_ATTEMPTED = False

_PYTEST_PATTERNS = [
    re.compile(r"\bFAILED\b"),
    re.compile(r"\bPASSED\b"),
    re.compile(r"={3,}"),
    re.compile(r"\bAssertionError\b"),
    re.compile(r"short test summary info", re.IGNORECASE),
]

_STACKTRACE_PATTERNS = [
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"at Object\.<anonymous>"),
    re.compile(r'File "[^"]+", line \d+'),
]


class ClassificationResult(BaseModel):
    log_type: str  # "pytest" | "stacktrace" | "unknown"
    token_count: int
    needs_compression: bool


def _get_encoding():
    """Lazily load and cache the tiktoken encoding. tiktoken fetches its BPE
    data over the network on first use; if that's unavailable (offline, or a
    restrictive egress policy), fall back to a character-based approximation
    rather than failing every caller at import time."""
    global _ENCODING, _ENCODING_LOAD_ATTEMPTED
    if not _ENCODING_LOAD_ATTEMPTED:
        _ENCODING_LOAD_ATTEMPTED = True
        try:
            _ENCODING = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODING = None
    return _ENCODING


def count_tokens(text: str) -> int:
    encoding = _get_encoding()
    if encoding is not None:
        return len(encoding.encode(text))
    # ~4 characters per token is a rough but serviceable approximation for
    # English text when tiktoken's data can't be fetched.
    return len(text) // 4


def classify_and_measure(text: str) -> ClassificationResult:
    token_count = count_tokens(text)

    if any(p.search(text) for p in _PYTEST_PATTERNS):
        log_type = "pytest"
    elif any(p.search(text) for p in _STACKTRACE_PATTERNS):
        log_type = "stacktrace"
    else:
        log_type = "unknown"

    return ClassificationResult(
        log_type=log_type,
        token_count=token_count,
        needs_compression=token_count > COMPRESSION_THRESHOLD_TOKENS,
    )
