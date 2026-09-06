import copy

from context_optimizer.cache_control import place_cache_control, place_system_cache_control


def _messages():
    return [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hi there"}]},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "run", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "output"}],
        },
    ]


def test_cache_control_lands_on_last_block_before_volatile_turn():
    result = place_cache_control(_messages())

    # The volatile turn (index 3, contains the most recent tool_result) stays unmarked.
    assert "cache_control" not in result[3]["content"][0]
    # The stable prefix ends at message index 2 -- its last block gets the marker.
    assert result[2]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    for idx in (0, 1):
        for block in result[idx]["content"]:
            assert "cache_control" not in block


def test_does_not_mutate_input():
    messages = _messages()
    original = copy.deepcopy(messages)
    place_cache_control(messages)
    assert messages == original


def test_handles_empty_messages():
    assert place_cache_control([]) == []


def test_place_system_cache_control_wraps_plain_string():
    result = place_system_cache_control("You are a coding agent.")
    assert result == [
        {
            "type": "text",
            "text": "You are a coding agent.",
            "cache_control": {"type": "ephemeral"},
        }
    ]


def test_place_system_cache_control_passes_through_none_and_lists():
    assert place_system_cache_control(None) is None

    already_structured = [{"type": "text", "text": "hi"}]
    assert place_system_cache_control(already_structured) is already_structured
