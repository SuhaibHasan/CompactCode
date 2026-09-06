from unittest.mock import MagicMock

from context_optimizer.compressors.fallback_llm_compressor import _FALLBACK_MODEL, compress_via_llm


class _FakeTextBlock:
    def __init__(self, text: str):
        self.type = "text"
        self.text = text


def test_compress_via_llm_calls_small_model_with_strict_prompt():
    client = MagicMock()
    client.messages.create.return_value = MagicMock(
        content=[_FakeTextBlock("KeyError: 'XYZ' at rules/currency.py:9. Rest summarized.")]
    )

    result = compress_via_llm("some huge unrecognized log text", client)

    assert result == "KeyError: 'XYZ' at rules/currency.py:9. Rest summarized."
    client.messages.create.assert_called_once()
    _, kwargs = client.messages.create.call_args
    assert kwargs["model"] == _FALLBACK_MODEL
    assert kwargs["messages"] == [{"role": "user", "content": "some huge unrecognized log text"}]
    assert "verbatim" in kwargs["system"].lower()


def test_system_prompt_requires_definitive_outcome_lines_preserved_verbatim():
    # Regression test for a real bug found via eval/run_eval.py: compressing a
    # pip install log used to extract a flat, undifferentiated name/version
    # list and paraphrase the actual "Successfully installed ..." line into a
    # vague summary sentence -- destroying the one piece of evidence
    # (that exact line, in pip's own wording) a downstream reader needs to
    # trust the outcome. The prompt must call out outcome lines specifically
    # and require them to be reproduced verbatim, not just say "verbatim" in
    # general terms.
    client = MagicMock()
    client.messages.create.return_value = MagicMock(content=[_FakeTextBlock("compressed")])

    compress_via_llm("some log text", client)

    _, kwargs = client.messages.create.call_args
    system_lower = kwargs["system"].lower()
    assert "successfully installed" in system_lower
    assert "verbatim" in system_lower


def test_compress_via_llm_concatenates_multiple_text_blocks_and_skips_others():
    client = MagicMock()
    non_text_block = MagicMock(type="other")
    client.messages.create.return_value = MagicMock(
        content=[_FakeTextBlock("part one. "), non_text_block, _FakeTextBlock("part two.")]
    )

    result = compress_via_llm("log text", client)

    assert result == "part one. part two."
