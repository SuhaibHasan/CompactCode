from pathlib import Path

from context_optimizer.compressors.pytest_compressor import compress_pytest_output
from context_optimizer.compressors.stacktrace_compressor import compress_stacktrace

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_compress_pytest_output_keeps_key_strings_and_shrinks():
    raw = (FIXTURES_DIR / "pytest_output_large.txt").read_text()
    compressed = compress_pytest_output(raw)

    assert len(compressed) < len(raw) * 0.6
    assert "test_create_user_returns_201" in compressed
    assert "test_delete_user_missing_returns_404" in compressed
    assert "assert 500 == 201" in compressed
    assert "assert 200 == 404" in compressed
    assert "2 failed, 60 passed" in compressed
    # 5 repeated occurrences of the same DeprecationWarning collapse to 1,
    # but the warning itself must survive (not be dropped wholesale).
    assert compressed.count("DeprecationWarning") == 1
    assert "on_event is deprecated" in compressed
    # Passing-test progress dots / captured-log noise should be dropped.
    assert "Captured log call" not in compressed


def test_compress_pytest_output_keeps_distinct_short_summary_lines():
    # Two ERROR lines that differ only in file path must NOT be fuzzy-deduped
    # into one -- each names a genuinely different failing test/module.
    raw = (
        "=========================== short test summary info ============================\n"
        "ERROR tests/test_alpha.py - requests.exceptions.ProxyError: HTTPSConnectionPool...\n"
        "ERROR tests/test_beta.py - requests.exceptions.ProxyError: HTTPSConnectionPool...\n"
        "ERROR tests/test_gamma.py - requests.exceptions.ProxyError: HTTPSConnectionPool...\n"
        "======================== 3 errors in 1.10s =========================\n"
    )
    compressed = compress_pytest_output(raw)

    assert "test_alpha.py" in compressed
    assert "test_beta.py" in compressed
    assert "test_gamma.py" in compressed


def test_compress_pytest_output_falls_back_to_stacktrace_for_collection_errors():
    # A pytest run with no FAILURES section but a raw traceback (e.g. a
    # module that raised on import) must not be silently discarded.
    raw = (
        "collected 0 items / 1 error\n\n"
        "=================================== ERRORS ====================================\n"
        "_________________ ERROR collecting tests/test_foo.py __________________\n"
        "Traceback (most recent call last):\n"
        '  File "tests/test_foo.py", line 3, in <module>\n'
        "    from mypkg import broken\n"
        '  File "mypkg/__init__.py", line 1, in <module>\n'
        "    raise ImportError(\"cannot import name 'broken'\")\n"
        "ImportError: cannot import name 'broken'\n"
        "=========================== short test summary info ============================\n"
        "ERROR tests/test_foo.py\n"
        "======================== 1 error in 0.05s =========================\n"
    )
    compressed = compress_pytest_output(raw)

    assert "ImportError: cannot import name 'broken'" in compressed
    assert "mypkg/__init__.py" in compressed


def test_compress_pytest_output_with_no_failures_keeps_names_and_summary():
    # Regression test: an earlier version collapsed a fully-green run down to
    # only the summary line, discarding every passed test's name. That broke
    # a real coder/tester/auditor pipeline -- a tester agent given only "50
    # passed" after writing its own 50-test suite had no way to verify those
    # were the tests that actually ran, didn't trust the terse result, and
    # burned many extra turns trying to re-confirm. See the module docstring.
    raw = (FIXTURES_DIR / "pytest_output_all_passed.txt").read_text()
    compressed = compress_pytest_output(raw)

    assert "84 passed in 3.21s" in compressed
    assert "tests/test_models.py::test_user_creation" in compressed
    assert "tests/test_models.py::test_user_deactivation_variant_4" in compressed
    # Still real compression: percentage/box-drawing noise is gone, even
    # though every test name is kept.
    assert len(compressed) < len(raw) * 0.8
    assert "[100%]" not in compressed


def test_compress_stacktrace_keeps_head_tail_and_collapses_middle():
    raw = (FIXTURES_DIR / "stacktrace_large.txt").read_text()
    compressed = compress_stacktrace(raw)

    assert len(compressed) < len(raw)
    assert "KeyError: 'XYZ'" in compressed
    assert "Traceback (most recent call last):" in compressed
    assert "main.py" in compressed  # outermost frame kept
    assert "currency.py" in compressed  # innermost frame kept
    assert "frames omitted" in compressed
    # A middle frame should have been dropped.
    assert "stage_two" not in compressed
    assert "stage_five" not in compressed


def test_compress_stacktrace_preserves_both_messages_in_chained_exception():
    raw = (FIXTURES_DIR / "stacktrace_chained_exception.txt").read_text()
    compressed = compress_stacktrace(raw)

    # Both exception messages and the connector between them must survive --
    # collapsing per traceback run (not globally) is what makes this possible.
    assert "sqlite3.OperationalError: no such table: users" in compressed
    assert "The above exception was the direct cause of the following exception:" in compressed
    assert "RuntimeError: failed to fetch user 42" in compressed
    assert compressed.count("Traceback (most recent call last):") == 2

    # The short first traceback (2 frames) should be untouched.
    assert "line 44, in fetch_user" in compressed
    assert "line 12, in execute" in compressed

    # The longer second traceback (7 frames) should have its middle collapsed.
    assert "frames omitted" in compressed
    assert "return handler(request)" not in compressed  # dropped middle frame


def test_compress_stacktrace_handles_js_style_trace():
    raw = (FIXTURES_DIR / "stacktrace_js_deep.txt").read_text()
    compressed = compress_stacktrace(raw)

    assert "TypeError: Cannot read properties of undefined (reading 'id')" in compressed
    assert "user.js" in compressed  # outermost frame kept
    assert "index.js" in compressed  # innermost frame kept
    assert "frames omitted" in compressed
    assert "_load" not in compressed  # dropped middle frame


def test_compress_stacktrace_leaves_short_trace_unchanged():
    raw = (
        'Traceback (most recent call last):\n'
        '  File "app.py", line 10, in <module>\n'
        "    main()\n"
        'File "app.py", line 6, in main\n'
        '    raise ValueError("boom")\n'
        "ValueError: boom\n"
    )
    compressed = compress_stacktrace(raw)

    assert "frames omitted" not in compressed
    assert "ValueError: boom" in compressed


def test_compressors_do_not_crash_on_empty_or_blank_input():
    assert compress_pytest_output("") == ""
    assert compress_stacktrace("") == ""
    assert compress_pytest_output("   \n  \n") == "   \n  \n"
    assert compress_stacktrace("   \n  \n") == "   \n  \n"
