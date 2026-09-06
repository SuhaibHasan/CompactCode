import copy

from context_optimizer.parser import extract_tool_result_blocks

SMALL_TEXT = "ok"
LARGE_TEXT = "line\n" * 300


def _messages():
    return [
        {"role": "user", "content": [{"type": "text", "text": "run the tests"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tool_1", "name": "run_tests", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tool_1", "content": SMALL_TEXT},
                {"type": "text", "text": "and this build log"},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tool_2", "name": "build", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_2",
                    "content": [{"type": "text", "text": LARGE_TEXT}],
                }
            ],
        },
    ]


def test_extracts_all_tool_result_blocks():
    refs = extract_tool_result_blocks(_messages())

    assert len(refs) == 2
    assert refs[0].text == SMALL_TEXT
    assert refs[0].tool_use_id == "tool_1"
    assert refs[1].text == LARGE_TEXT
    assert refs[1].tool_use_id == "tool_2"


def test_does_not_mutate_input():
    messages = _messages()
    original = copy.deepcopy(messages)
    extract_tool_result_blocks(messages)
    assert messages == original


def test_message_index_and_block_index_are_correct():
    refs = extract_tool_result_blocks(_messages())

    assert refs[0].message_index == 2
    assert refs[0].block_index == 0
    assert refs[1].message_index == 4
    assert refs[1].block_index == 0
