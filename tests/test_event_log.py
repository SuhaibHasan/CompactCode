"""Tests for the event log, deterministic replay, and cost tracking."""

import json

import pytest

from agentmeshai.event_log import (
    COST_KEY,
    CostTracker,
    EventLog,
    INPUT_HASH_KEY,
    RESPONSE_KEY,
    ReplayDivergenceError,
    ReplayLog,
    ReplayMismatchError,
    UnknownModelError,
    event_from_dict,
    event_to_dict,
    hash_input,
)
from agentmeshai.models import Event, EventType


def make_event(event_type: EventType = EventType.TOOL_CALL, **payload) -> Event:
    """Build an event with an arbitrary payload."""
    return Event(type=event_type, agent_name="researcher", payload=payload)


def llm_call(model: str, input_tokens: int, output_tokens: int, **extra) -> Event:
    """Build a billable LLM_CALL event."""
    return Event(
        type=EventType.LLM_CALL,
        agent_name="researcher",
        payload={
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            **extra,
        },
    )


# ---------------------------------------------------------------------------
# Appending and retrieval
# ---------------------------------------------------------------------------


def test_append_assigns_monotonic_sequence_numbers() -> None:
    log = EventLog()
    events = [make_event(step=i) for i in range(4)]
    for event in events:
        log.append(event)

    assert [event.seq for event in events] == [0, 1, 2, 3]
    assert len(log) == 4


def test_append_stamps_run_id() -> None:
    log = EventLog(run_id="run-a")
    event = make_event()
    log.append(event)

    assert event.run_id == "run-a"


def test_append_preserves_an_existing_run_id() -> None:
    log = EventLog(run_id="run-a")
    event = make_event()
    event.run_id = "run-b"
    log.append(event)

    assert event.run_id == "run-b"


def test_get_events_returns_events_in_order() -> None:
    log = EventLog()
    for i in range(5):
        log.append(make_event(step=i))

    retrieved = log.get_events()
    assert [event.seq for event in retrieved] == [0, 1, 2, 3, 4]
    assert [event.payload["step"] for event in retrieved] == [0, 1, 2, 3, 4]


def test_get_events_filters_by_run_id() -> None:
    log = EventLog()
    for run_id, step in (("run-a", 0), ("run-b", 1), ("run-a", 2)):
        event = make_event(step=step)
        event.run_id = run_id
        log.append(event)

    run_a = log.get_events("run-a")
    assert [event.payload["step"] for event in run_a] == [0, 2]
    assert [event.payload["step"] for event in log.get_events("run-b")] == [1]
    assert log.get_events("run-missing") == []


def test_append_persists_to_jsonl_on_disk(tmp_path) -> None:
    path = tmp_path / "nested" / "run.jsonl"
    log = EventLog(path, run_id="run-a")
    log.append(make_event(step=0))
    log.append(make_event(step=1))

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["payload"]["step"] == 0
    assert first["seq"] == 0
    assert first["run_id"] == "run-a"
    assert first["type"] == "TOOL_CALL"


def test_events_property_is_a_copy() -> None:
    log = EventLog()
    log.append(make_event())

    log.events.append(make_event())
    assert len(log) == 1


def test_iterating_a_log_yields_events_in_order() -> None:
    log = EventLog()
    for i in range(3):
        log.append(make_event(step=i))

    assert [event.payload["step"] for event in log] == [0, 1, 2]


# ---------------------------------------------------------------------------
# Serialization round trip
# ---------------------------------------------------------------------------


def test_event_dict_round_trip_is_identical() -> None:
    original = Event(
        type=EventType.TOOL_RESULT,
        agent_name="researcher",
        payload={"result": {"hits": [1, 2]}, "error": None},
        parent_event_id="parent-id",
        run_id="run-a",
        seq=7,
    )

    assert event_from_dict(event_to_dict(original)) == original


def test_to_jsonl_and_from_jsonl_produce_identical_events(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    log = EventLog(run_id="run-a")
    log.append(make_event(EventType.AGENT_START, goal="find the answer"))
    log.append(llm_call("claude-opus-5", 1_000, 500))
    log.append(make_event(EventType.TOOL_CALL, tool="search", args={"q": "x"}))
    log.append(make_event(EventType.AGENT_COMPLETE, answer="42"))

    log.to_jsonl(path)
    reloaded = EventLog.from_jsonl(path)

    assert reloaded.get_events() == log.get_events()
    assert [event.seq for event in reloaded.get_events()] == [0, 1, 2, 3]
    assert reloaded.get_events("run-a") == log.get_events("run-a")


def test_to_jsonl_overwrites_rather_than_appending(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    log = EventLog()
    log.append(make_event(step=0))

    log.to_jsonl(path)
    log.to_jsonl(path)

    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 1


def test_reloading_restores_cost_without_double_counting(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    log = EventLog()
    log.append(llm_call("claude-opus-5", 1_000_000, 1_000_000))
    original_total = log.total_cost_usd

    log.to_jsonl(path)
    reloaded = EventLog.from_jsonl(path)

    assert original_total == pytest.approx(30.00)
    assert reloaded.total_cost_usd == pytest.approx(original_total)


def test_from_jsonl_restores_recorded_cost_rather_than_recomputing(
    tmp_path,
) -> None:
    """A recorded cost is trusted as-is, not re-derived from token counts."""
    path = tmp_path / "run.jsonl"
    log = EventLog()
    # A cost that recomputation would never produce: the tokens price at
    # $30.00, but the recorded figure is deliberately different. If reload
    # recomputed, the total would come back as 30.00 instead.
    log.append(
        llm_call("claude-opus-5", 1_000_000, 1_000_000, **{COST_KEY: 7.77})
    )
    assert log.total_cost_usd == pytest.approx(7.77)

    log.to_jsonl(path)
    reloaded = EventLog.from_jsonl(path)

    assert reloaded.total_cost_usd == pytest.approx(7.77)
    assert reloaded.cost_tracker.call_count == 1


def test_reloading_twice_does_not_compound_costs(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    log = EventLog()
    log.append(llm_call("claude-opus-5", 1_000_000, 1_000_000))
    log.to_jsonl(path)

    once = EventLog.from_jsonl(path)
    once.to_jsonl(path)
    twice = EventLog.from_jsonl(path)

    assert twice.total_cost_usd == pytest.approx(log.total_cost_usd)
    assert len(twice) == len(log)


def test_from_jsonl_does_not_write_back_to_the_source(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    log = EventLog()
    log.append(make_event(step=0))
    log.to_jsonl(path)

    reloaded = EventLog.from_jsonl(path)
    # The loaded log holds no file handle or path at all.
    assert reloaded.path is None

    reloaded.append(make_event(step=1))

    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 1


# ---------------------------------------------------------------------------
# Input hashing
# ---------------------------------------------------------------------------


def test_hash_input_is_stable_across_key_order() -> None:
    assert hash_input({"a": 1, "b": 2}) == hash_input({"b": 2, "a": 1})


def test_hash_input_is_stable_for_nested_key_order() -> None:
    left = {"outer": {"a": 1, "b": {"x": 1, "y": 2}}}
    right = {"outer": {"b": {"y": 2, "x": 1}, "a": 1}}
    assert hash_input(left) == hash_input(right)


def test_hash_input_differs_for_different_content() -> None:
    assert hash_input({"prompt": "hello"}) != hash_input({"prompt": "world"})


def test_hash_input_returns_an_md5_hex_digest() -> None:
    digest = hash_input({"prompt": "hello"})
    assert len(digest) == 32
    assert set(digest) <= set("0123456789abcdef")


def test_hash_input_handles_non_serializable_values() -> None:
    assert hash_input({"when": object()})  # falls back to str(), does not raise


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def record_run(path) -> tuple[str, str]:
    """Record a run with two distinct LLM calls; return their input hashes."""
    first = hash_input({"model": "claude-opus-5", "prompt": "step one"})
    second = hash_input({"model": "claude-opus-5", "prompt": "step two"})

    log = EventLog(run_id="run-a")
    log.append(
        Event(
            type=EventType.LLM_CALL,
            agent_name="researcher",
            payload={
                "model": "claude-opus-5",
                "input_tokens": 100,
                "output_tokens": 50,
                INPUT_HASH_KEY: first,
                RESPONSE_KEY: "the first answer",
            },
        )
    )
    log.append(
        Event(
            type=EventType.LLM_CALL,
            agent_name="researcher",
            payload={
                "model": "claude-opus-5",
                "input_tokens": 120,
                "output_tokens": 60,
                INPUT_HASH_KEY: second,
                RESPONSE_KEY: "the second answer",
            },
        )
    )
    log.to_jsonl(path)
    return first, second


def test_replay_returns_recorded_response_for_matching_hash(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    first, second = record_run(path)

    replay = ReplayLog(path)
    assert replay.get_recorded_response(EventType.LLM_CALL, first) == (
        "the first answer"
    )
    assert replay.get_recorded_response(EventType.LLM_CALL, second) == (
        "the second answer"
    )


def test_replay_accepts_the_event_type_as_a_string(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    first, _ = record_run(path)

    replay = ReplayLog(path)
    assert replay.get_recorded_response("LLM_CALL", first) == "the first answer"


def test_replay_raises_a_clear_error_for_an_unknown_hash(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    record_run(path)

    replay = ReplayLog(path)
    with pytest.raises(ReplayMismatchError) as excinfo:
        replay.get_recorded_response(EventType.LLM_CALL, "not-a-recorded-hash")

    message = str(excinfo.value)
    assert "diverged" in message
    assert "not-a-recorded-hash" in message
    assert "LLM_CALL" in message


def test_replay_raises_for_a_matching_hash_of_the_wrong_event_type(
    tmp_path,
) -> None:
    path = tmp_path / "run.jsonl"
    first, _ = record_run(path)

    replay = ReplayLog(path)
    with pytest.raises(ReplayMismatchError):
        replay.get_recorded_response(EventType.TOOL_CALL, first)


def test_has_recorded_response_reports_membership(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    first, _ = record_run(path)

    replay = ReplayLog(path)
    assert replay.has_recorded_response(EventType.LLM_CALL, first)
    assert not replay.has_recorded_response(EventType.LLM_CALL, "nope")


def record_repeated_key(path, run_id: str = "run-a") -> str:
    """Record a run that makes the same call twice; return its input hash."""
    input_hash = hash_input({"prompt": "same question"})

    log = EventLog(run_id=run_id)
    for answer in ("first", "second"):
        log.append(
            Event(
                type=EventType.TOOL_CALL,
                agent_name="researcher",
                payload={INPUT_HASH_KEY: input_hash, RESPONSE_KEY: answer},
            )
        )
    log.to_jsonl(path)
    return input_hash


def test_replay_serves_repeated_calls_in_recorded_order(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    input_hash = record_repeated_key(path)

    replay = ReplayLog(path)
    assert replay.get_recorded_response(EventType.TOOL_CALL, input_hash) == "first"
    assert replay.get_recorded_response(EventType.TOOL_CALL, input_hash) == "second"

    replay.reset_cursors()
    assert replay.get_recorded_response(EventType.TOOL_CALL, input_hash) == "first"


def test_replay_raises_divergence_when_recorded_responses_are_exhausted(
    tmp_path,
) -> None:
    path = tmp_path / "run.jsonl"
    input_hash = record_repeated_key(path)

    replay = ReplayLog(path)
    replay.get_recorded_response(EventType.TOOL_CALL, input_hash)
    replay.get_recorded_response(EventType.TOOL_CALL, input_hash)

    with pytest.raises(ReplayDivergenceError) as excinfo:
        replay.get_recorded_response(EventType.TOOL_CALL, input_hash)

    error = excinfo.value
    assert error.run_id == "run-a"
    assert error.seq == 1  # last recorded event for this key
    assert error.event_type is EventType.TOOL_CALL
    assert error.input_hash == input_hash
    assert error.recorded_count == 2
    assert error.requested_count == 3
    assert "TOOL_CALL" in str(error)
    assert input_hash in str(error)


def test_replay_divergence_counts_keep_climbing_across_attempts(
    tmp_path,
) -> None:
    path = tmp_path / "run.jsonl"
    input_hash = record_repeated_key(path)

    replay = ReplayLog(path)
    for _ in range(2):
        replay.get_recorded_response(EventType.TOOL_CALL, input_hash)

    requested = []
    for _ in range(2):
        with pytest.raises(ReplayDivergenceError) as excinfo:
            replay.get_recorded_response(EventType.TOOL_CALL, input_hash)
        requested.append(excinfo.value.requested_count)

    assert requested == [3, 4]


def test_replay_repeat_last_returns_the_last_recorded_response(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    input_hash = record_repeated_key(path)

    replay = ReplayLog(path, on_exhaustion="repeat_last")
    assert replay.get_recorded_response(EventType.TOOL_CALL, input_hash) == "first"
    assert replay.get_recorded_response(EventType.TOOL_CALL, input_hash) == "second"
    # Exhausted, but the forgiving policy was explicitly opted into.
    assert replay.get_recorded_response(EventType.TOOL_CALL, input_hash) == "second"
    assert replay.get_recorded_response(EventType.TOOL_CALL, input_hash) == "second"


@pytest.mark.parametrize("on_exhaustion", ["raise", "repeat_last"])
def test_replay_of_exact_call_counts_never_diverges(
    tmp_path, on_exhaustion: str
) -> None:
    path = tmp_path / "run.jsonl"
    input_hash = record_repeated_key(path)

    replay = ReplayLog(path, on_exhaustion=on_exhaustion)
    # Exactly as many requests as there were recorded calls.
    assert [
        replay.get_recorded_response(EventType.TOOL_CALL, input_hash)
        for _ in range(2)
    ] == ["first", "second"]


@pytest.mark.parametrize("on_exhaustion", ["raise", "repeat_last"])
def test_replay_of_a_full_recording_never_diverges(
    tmp_path, on_exhaustion: str
) -> None:
    path = tmp_path / "run.jsonl"
    first, second = record_run(path)

    replay = ReplayLog(path, on_exhaustion=on_exhaustion)
    assert replay.get_recorded_response(EventType.LLM_CALL, first) == (
        "the first answer"
    )
    assert replay.get_recorded_response(EventType.LLM_CALL, second) == (
        "the second answer"
    )


def test_replay_defaults_to_raising_on_exhaustion(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    record_repeated_key(path)

    assert ReplayLog(path).on_exhaustion == "raise"


def test_replay_rejects_an_unknown_exhaustion_policy(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    record_repeated_key(path)

    with pytest.raises(ValueError, match="on_exhaustion"):
        ReplayLog(path, on_exhaustion="ignore")


def test_replay_from_jsonl_passes_through_the_exhaustion_policy(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    input_hash = record_repeated_key(path)

    replay = ReplayLog.from_jsonl(path, on_exhaustion="repeat_last")
    assert replay.on_exhaustion == "repeat_last"
    for _ in range(3):
        replay.get_recorded_response(EventType.TOOL_CALL, input_hash)


def test_reset_cursors_clears_a_divergence(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    input_hash = record_repeated_key(path)

    replay = ReplayLog(path)
    for _ in range(2):
        replay.get_recorded_response(EventType.TOOL_CALL, input_hash)
    with pytest.raises(ReplayDivergenceError):
        replay.get_recorded_response(EventType.TOOL_CALL, input_hash)

    replay.reset_cursors()
    assert replay.get_recorded_response(EventType.TOOL_CALL, input_hash) == "first"


def test_replay_loads_the_full_event_log(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    record_run(path)

    replay = ReplayLog(path)
    assert len(replay) == 2
    assert [event.seq for event in replay.get_events()] == [0, 1]
    assert replay.get_events("run-a") == replay.get_events()


def test_replay_from_jsonl_classmethod(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    first, _ = record_run(path)

    replay = ReplayLog.from_jsonl(path)
    assert isinstance(replay, ReplayLog)
    assert replay.get_recorded_response(EventType.LLM_CALL, first) == (
        "the first answer"
    )


def test_replay_does_not_write_back_to_the_recording(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    record_run(path)
    before = path.read_text(encoding="utf-8")

    replay = ReplayLog(path)
    # The recording is read once and then let go of — the log is not bound
    # to it, so no append can ever land back in the source file.
    assert replay.path is None
    assert replay.source_path == path

    replay.append(make_event(step="new"))

    assert path.read_text(encoding="utf-8") == before


def test_replay_can_record_new_events_to_a_separate_file(tmp_path) -> None:
    source = tmp_path / "run.jsonl"
    destination = tmp_path / "replay.jsonl"
    record_run(source)
    before = source.read_text(encoding="utf-8")

    replay = ReplayLog(source, path=destination)
    # Loading the recording must not echo it into the destination.
    assert not destination.exists()

    replay.append(make_event(EventType.AGENT_COMPLETE, answer="42"))

    assert len(destination.read_text(encoding="utf-8").strip().splitlines()) == 1
    assert source.read_text(encoding="utf-8") == before
    # Sequence numbers continue on from the recording.
    assert [event.seq for event in replay.get_events()] == [0, 1, 2]


def test_replay_falls_back_to_the_whole_payload_without_a_response_key(
    tmp_path,
) -> None:
    path = tmp_path / "run.jsonl"
    input_hash = hash_input({"tool": "search"})

    log = EventLog()
    log.append(
        Event(
            type=EventType.TOOL_RESULT,
            agent_name="researcher",
            payload={INPUT_HASH_KEY: input_hash, "hits": [1, 2]},
        )
    )
    log.to_jsonl(path)

    replay = ReplayLog(path)
    recorded = replay.get_recorded_response(EventType.TOOL_RESULT, input_hash)
    assert recorded == {INPUT_HASH_KEY: input_hash, "hits": [1, 2]}


# ---------------------------------------------------------------------------
# Cost tracking
# ---------------------------------------------------------------------------


def test_cost_tracker_prices_opus() -> None:
    tracker = CostTracker()
    # Opus 5: $5.00 / 1M input, $25.00 / 1M output.
    cost = tracker.add_call("claude-opus-5", 1_000_000, 1_000_000)

    assert cost == pytest.approx(30.00)
    assert tracker.total_cost_usd == pytest.approx(30.00)
    assert tracker.call_count == 1


def test_cost_tracker_prices_haiku() -> None:
    tracker = CostTracker()
    # Haiku 4.5: $1.00 / 1M input, $5.00 / 1M output.
    cost = tracker.add_call("claude-haiku-4-5", 2_000_000, 500_000)

    assert cost == pytest.approx(2.00 + 2.50)
    assert tracker.total_cost_usd == pytest.approx(4.50)


def test_cost_tracker_prices_sonnet() -> None:
    tracker = CostTracker()
    # Sonnet 5: $3.00 / 1M input, $15.00 / 1M output.
    assert tracker.add_call("claude-sonnet-5", 1_000_000, 200_000) == pytest.approx(
        3.00 + 3.00
    )


def test_cost_tracker_accumulates_across_calls() -> None:
    tracker = CostTracker()
    tracker.add_call("claude-opus-5", 1_000_000, 0)  # $5.00
    tracker.add_call("claude-haiku-4-5", 1_000_000, 0)  # $1.00
    tracker.add_call("claude-sonnet-5", 1_000_000, 0)  # $3.00

    assert tracker.total_cost_usd == pytest.approx(9.00)
    assert tracker.call_count == 3


def test_cost_tracker_resolves_dated_model_ids_by_prefix() -> None:
    tracker = CostTracker()
    dated = tracker.estimate("claude-haiku-4-5-20251001", 1_000_000, 1_000_000)
    base = tracker.estimate("claude-haiku-4-5", 1_000_000, 1_000_000)

    assert dated == pytest.approx(base)


def test_cost_tracker_raises_for_an_unknown_model() -> None:
    tracker = CostTracker()
    with pytest.raises(UnknownModelError):
        tracker.add_call("some-other-llm", 100, 100)


def test_cost_tracker_prices_gemini_and_groq_llama_models() -> None:
    tracker = CostTracker()
    # Gemini 3.1 Pro: $2.00 / 1M input, $12.00 / 1M output.
    assert tracker.estimate("gemini-3.1-pro-preview", 1_000_000, 1_000_000) == pytest.approx(
        2.00 + 12.00
    )
    # Groq-hosted Llama 4 Scout: $0.11 / 1M input, $0.34 / 1M output.
    assert tracker.estimate(
        "llama-4-scout-17b-16e-instruct", 1_000_000, 1_000_000
    ) == pytest.approx(0.11 + 0.34)


def test_cost_tracker_supports_custom_pricing() -> None:
    tracker = CostTracker()
    tracker.set_pricing("my-model", input_price=1e-6, output_price=2e-6)

    assert tracker.add_call("my-model", 1_000_000, 1_000_000) == pytest.approx(3.00)


def test_cost_tracker_estimate_does_not_accumulate() -> None:
    tracker = CostTracker()
    tracker.estimate("claude-opus-5", 1_000_000, 1_000_000)

    assert tracker.total_cost_usd == 0.0
    assert tracker.call_count == 0


def test_cost_tracker_reset_keeps_pricing() -> None:
    tracker = CostTracker()
    tracker.add_call("claude-opus-5", 1_000, 1_000)
    tracker.reset()

    assert tracker.total_cost_usd == 0.0
    assert tracker.call_count == 0
    assert tracker.estimate("claude-opus-5", 1_000_000, 0) == pytest.approx(5.00)


def test_default_pricing_is_not_shared_between_trackers() -> None:
    tracker = CostTracker()
    tracker.set_pricing("claude-opus-5", input_price=0.0, output_price=0.0)

    assert CostTracker().estimate("claude-opus-5", 1_000_000, 0) == pytest.approx(
        5.00
    )


# ---------------------------------------------------------------------------
# Cost tracking wired into the event log
# ---------------------------------------------------------------------------


def test_event_log_prices_llm_call_events_automatically() -> None:
    log = EventLog()
    event = llm_call("claude-opus-5", 1_000_000, 1_000_000)
    log.append(event)

    assert event.payload[COST_KEY] == pytest.approx(30.00)
    assert log.total_cost_usd == pytest.approx(30.00)


def test_event_log_running_total_accumulates() -> None:
    log = EventLog()
    log.append(llm_call("claude-opus-5", 1_000_000, 0))  # $5.00
    log.append(llm_call("claude-haiku-4-5", 1_000_000, 0))  # $1.00

    assert log.total_cost_usd == pytest.approx(6.00)


def test_event_log_does_not_price_non_llm_events() -> None:
    log = EventLog()
    log.append(make_event(EventType.TOOL_CALL, model="claude-opus-5"))

    assert log.total_cost_usd == 0.0


def test_event_log_skips_llm_calls_without_a_model() -> None:
    log = EventLog()
    event = Event(
        type=EventType.LLM_CALL, agent_name="researcher", payload={"prompt": "hi"}
    )
    log.append(event)

    assert COST_KEY not in event.payload
    assert log.total_cost_usd == 0.0


def test_event_log_accepts_a_shared_cost_tracker() -> None:
    tracker = CostTracker()
    first = EventLog(cost_tracker=tracker)
    second = EventLog(cost_tracker=tracker)

    first.append(llm_call("claude-opus-5", 1_000_000, 0))  # $5.00
    second.append(llm_call("claude-haiku-4-5", 1_000_000, 0))  # $1.00

    assert tracker.total_cost_usd == pytest.approx(6.00)
    assert first.total_cost_usd == pytest.approx(6.00)


def test_persisted_llm_call_records_its_cost(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    log = EventLog(path)
    log.append(llm_call("claude-opus-5", 1_000_000, 1_000_000))

    recorded = json.loads(path.read_text(encoding="utf-8").strip())
    assert recorded["payload"][COST_KEY] == pytest.approx(30.00)
