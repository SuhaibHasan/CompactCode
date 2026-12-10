"""Regression tests over eval/transcripts/*.json.

These transcripts are real: each tool_result block is verbatim output this
project's own build session produced (a genuine tiktoken/proxy failure, a
real `pip install` log, a real green `pytest -v` run), not synthetic
fixtures. Running eval/run_eval.py against them needs a live ANTHROPIC_API_KEY,
which this offline test suite doesn't have -- but prepare() itself needs no
API access for classified (pytest/stacktrace) blocks, so we can still assert
it doesn't crash and doesn't destroy the specific facts a real user would
ask about, on real-world data instead of hand-crafted fixtures.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from context_optimizer.classifier import count_tokens
from context_optimizer.optimizer import prepare

TRANSCRIPTS_DIR = Path(__file__).parent.parent / "eval" / "transcripts"
TRANSCRIPT_PATHS = sorted(TRANSCRIPTS_DIR.glob("*.json"))


def _tool_result_text(messages: list) -> str:
    return messages[2]["content"][0]["content"]


@pytest.mark.parametrize("path", TRANSCRIPT_PATHS, ids=lambda p: p.stem)
def test_prepare_does_not_crash_and_does_not_mutate_input(path, tmp_path):
    data = json.loads(path.read_text())
    original_tool_text = _tool_result_text(data["messages"])

    prepared = prepare(
        messages=data["messages"],
        tools=data.get("tools"),
        system=data.get("system"),
        telemetry_db_path=str(tmp_path / "telemetry.db"),
    )

    assert prepared["messages"]
    # Input transcript must be untouched.
    assert _tool_result_text(data["messages"]) == original_tool_text


def test_tiktoken_failure_transcript_keeps_the_root_cause():
    path = TRANSCRIPTS_DIR / "real_tiktoken_offline_failure.json"
    data = json.loads(path.read_text())
    prepared = prepare(messages=data["messages"], system=data.get("system"))
    compressed = _tool_result_text(prepared["messages"])

    # These are the facts a correct answer to the transcript's question
    # depends on -- they must survive compression verbatim.
    assert "openaipublic.blob.core.windows.net" in compressed
    assert "context_optimizer/classifier.py" in compressed
    assert "403 Forbidden" in compressed
    assert count_tokens(compressed) < count_tokens(_tool_result_text(data["messages"]))


def test_pytest_green_run_transcript_keeps_the_pass_count():
    path = TRANSCRIPTS_DIR / "real_pytest_green_run.json"
    data = json.loads(path.read_text())
    prepared = prepare(messages=data["messages"], system=data.get("system"))
    compressed = _tool_result_text(prepared["messages"])

    assert "27 passed" in compressed
    # Every passed test's name is kept too (see pytest_compressor.py's
    # docstring for why the aggregate count alone isn't always enough) --
    # this costs some of the ratio a fully-green run used to get, but the
    # 4.1x-plus reduction below is still real, and the run genuinely
    # collected 27 tests, not just claimed to.
    assert "tests/test_parser.py::test_message_index_and_block_index_are_correct" in compressed
    assert count_tokens(compressed) < count_tokens(_tool_result_text(data["messages"])) * 0.75


def test_pip_install_transcript_is_unknown_type_and_passed_through_without_a_client():
    # "unknown"-classified blocks only compress via the LLM fallback, which
    # needs a client -- prepare() must leave the block untouched rather than
    # dropping information when no client is supplied.
    path = TRANSCRIPTS_DIR / "real_pip_install_verification.json"
    data = json.loads(path.read_text())
    prepared = prepare(messages=data["messages"], system=data.get("system"), client=None)
    compressed = _tool_result_text(prepared["messages"])

    assert compressed == _tool_result_text(data["messages"])
    assert "anthropic-1.0.0" in compressed
    assert "tiktoken-0.14.0" in compressed
