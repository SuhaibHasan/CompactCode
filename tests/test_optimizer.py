from pathlib import Path
from unittest.mock import MagicMock

import pytest

from context_optimizer.classifier import count_tokens
from context_optimizer.optimizer import clear_compression_cache, prepare

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolated_compression_cache():
    # prepare() memoizes compressed output across calls by design (see
    # optimizer.py) -- without resetting it between tests, an earlier
    # test's mocked/real compression result could leak into a later test
    # that expects to observe a fresh compressor invocation.
    clear_compression_cache()
    yield
    clear_compression_cache()


def test_prepare_compresses_large_pytest_block_and_preserves_errors(tmp_path):
    raw_pytest_output = (FIXTURES_DIR / "pytest_output_large.txt").read_text()

    messages = [
        {"role": "user", "content": [{"type": "text", "text": "run the test suite"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "run_tests", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": raw_pytest_output}],
        },
    ]

    result = prepare(
        messages=messages,
        system="You are a coding agent.",
        telemetry_db_path=str(tmp_path / "telemetry.db"),
    )

    assert result["system"] == [
        {
            "type": "text",
            "text": "You are a coding agent.",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    compressed_text = result["messages"][2]["content"][0]["content"]

    assert count_tokens(compressed_text) < count_tokens(raw_pytest_output)
    assert "test_create_user_returns_201" in compressed_text
    assert "assert 500 == 201" in compressed_text

    # Original input must be untouched.
    assert messages[2]["content"][0]["content"] == raw_pytest_output

    # cache_control should land on the stable prefix (message index 1, the tool_use turn).
    assert result["messages"][1]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_prepare_leaves_small_blocks_untouched(tmp_path):
    messages = [
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok, 3 passed"}],
        }
    ]

    result = prepare(messages=messages, telemetry_db_path=str(tmp_path / "telemetry.db"))
    assert result["messages"][0]["content"][0]["content"] == "ok, 3 passed"


def test_prepare_memoizes_compression_across_calls(tmp_path):
    # A real agent loop calls prepare() fresh on the FULL, growing history
    # every turn -- so the same tool_result block from an earlier turn gets
    # passed to prepare() again and again. Without memoization, the LLM
    # fallback path would recompress it with a fresh (non-deterministic)
    # model call every time, producing different text turn to turn and
    # breaking Anthropic's prompt cache (a strict byte-for-byte prefix
    # match) on every one of those turns -- this is exactly the bug
    # memoization fixes. Simulate that with a mock client that would return
    # a DIFFERENT compressed result on a second call if it were actually
    # invoked again.
    large_unknown_text = "build output line\n" * 200  # >500 tokens, no pytest/stacktrace markers

    class _TextBlock:
        def __init__(self, text):
            self.type = "text"
            self.text = text

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = [
        MagicMock(content=[_TextBlock("first compression result")]),
        MagicMock(content=[_TextBlock("SHOULD NEVER BE RETURNED -- second call")]),
    ]

    def make_messages():
        return [
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": large_unknown_text}],
            }
        ]

    telemetry_db = str(tmp_path / "telemetry.db")
    result1 = prepare(messages=make_messages(), client=mock_client, telemetry_db_path=telemetry_db)
    result2 = prepare(messages=make_messages(), client=mock_client, telemetry_db_path=telemetry_db)

    compressed1 = result1["messages"][0]["content"][0]["content"]
    compressed2 = result2["messages"][0]["content"][0]["content"]

    assert compressed1 == "first compression result"
    assert compressed2 == "first compression result"  # memoized, not re-compressed
    mock_client.messages.create.assert_called_once()  # the LLM fallback ran only once
