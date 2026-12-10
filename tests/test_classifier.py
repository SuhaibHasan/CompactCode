from pathlib import Path

from context_optimizer.classifier import COMPRESSION_THRESHOLD_TOKENS, classify_and_measure

FIXTURES_DIR = Path(__file__).parent / "fixtures"

PYTEST_SNIPPET = (
    """
============================= test session starts ==============================
collected 3 items

tests/test_foo.py .F.                                                     [100%]

=================================== FAILURES ===================================
___________________________________ test_bar ____________________________________

    def test_bar():
>       assert 1 == 2
E       AssertionError: assert 1 == 2

tests/test_foo.py:5: AssertionError
======================== 1 failed, 2 passed in 0.12s =======================
"""
    * 20
)

STACKTRACE_SNIPPET = (
    """
Traceback (most recent call last):
  File "app.py", line 10, in <module>
    main()
  File "app.py", line 6, in main
    raise ValueError("boom")
ValueError: boom
"""
    * 20
)

UNKNOWN_SNIPPET = "build step " + ("output line with build details\n" * 200)

SMALL_TEXT = "all good, nothing to see here"


def test_classifies_pytest_output():
    result = classify_and_measure(PYTEST_SNIPPET)
    assert result.log_type == "pytest"
    assert result.token_count > COMPRESSION_THRESHOLD_TOKENS
    assert result.needs_compression is True


def test_classifies_stacktrace():
    result = classify_and_measure(STACKTRACE_SNIPPET)
    assert result.log_type == "stacktrace"
    assert result.needs_compression is True


def test_classifies_unknown():
    result = classify_and_measure(UNKNOWN_SNIPPET)
    assert result.log_type == "unknown"
    assert result.needs_compression is True


def test_small_block_passes_through_untouched():
    result = classify_and_measure(SMALL_TEXT)
    assert result.needs_compression is False
    assert result.token_count < COMPRESSION_THRESHOLD_TOKENS


def test_classifies_pytest_run_with_no_failures():
    raw = (FIXTURES_DIR / "pytest_output_all_passed.txt").read_text()
    result = classify_and_measure(raw)
    assert result.log_type == "pytest"
    assert result.needs_compression is True


def test_classifies_chained_exception_as_stacktrace():
    raw = (FIXTURES_DIR / "stacktrace_chained_exception.txt").read_text()
    result = classify_and_measure(raw)
    assert result.log_type == "stacktrace"


def test_classifies_js_style_trace_as_stacktrace():
    raw = (FIXTURES_DIR / "stacktrace_js_deep.txt").read_text()
    result = classify_and_measure(raw)
    assert result.log_type == "stacktrace"


def test_handles_empty_and_whitespace_text():
    result = classify_and_measure("")
    assert result.log_type == "unknown"
    assert result.token_count == 0
    assert result.needs_compression is False

    result = classify_and_measure("   \n  ")
    assert result.needs_compression is False
