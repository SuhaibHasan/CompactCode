"""End-to-end tests for task mode (Step 4): `run_task` and the `compy do` CLI.

The build sequence's own spec: a small sample repo with a deliberately
introduced simple task, run task mode against it, assert the file was
actually changed correctly and the run completed within budget. No real
API call — a fake client cans the model's turns, exactly like the rest
of the suite.
"""

from __future__ import annotations

import sys
from pathlib import Path

from agentmeshai.cli import build_parser, format_summary, main
from agentmeshai.models import RunStatus
from agentmeshai.task_mode import TaskSummary, run_task
from tests.test_agent import FakeClient, FakeResponse, text_block, tool_use_block
from tests.test_tools import make_diff

BEFORE = "def add(a, b):\n    return a + b\n"
AFTER = 'def add(a, b):\n    """Return the sum of a and b."""\n    return a + b\n'


def sample_repo(tmp_path: Path) -> Path:
    (tmp_path / "calc.py").write_text(BEFORE)
    return tmp_path


def verify_cmd() -> str:
    return f'{sys.executable} -c "import calc; assert calc.add(1, 2) == 3"'


# ---------------------------------------------------------------------------
# The build sequence's own end-to-end scenario
# ---------------------------------------------------------------------------


def test_task_mode_adds_a_docstring_and_completes_within_budget(tmp_path) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "calc.py"})], "tool_use"),
            FakeResponse(
                [
                    tool_use_block(
                        "tu_2",
                        "apply_patch",
                        {"path": "calc.py", "diff": make_diff("calc.py", BEFORE, AFTER)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse(
                [tool_use_block("tu_3", "run_command", {"cmd": verify_cmd()})],
                "tool_use",
            ),
            FakeResponse(
                [text_block("Added a docstring to add(). Verified with a quick import check (exit 0).")],
                "end_turn",
            ),
        ]
    )

    summary = run_task(
        "Add a docstring to the add function in calc.py describing what it does.",
        project,
        client=client,
    )

    # The file was actually changed correctly.
    assert (project / "calc.py").read_text() == AFTER

    # The run completed within budget, not by exhausting it.
    assert summary.status == "COMPLETE"
    assert summary.budget_exceeded is False

    # The summary reports what actually happened.
    assert summary.files_changed == ["calc.py"]
    assert len(summary.commands_run) == 1
    assert summary.commands_run[0]["cmd"] == verify_cmd()
    assert summary.commands_run[0]["returncode"] == 0
    assert "docstring" in summary.final_answer.lower()
    assert summary.total_input_tokens > 0
    assert summary.total_output_tokens > 0
    assert summary.total_cost_usd > 0


def test_task_mode_records_a_replayable_event_log(tmp_path) -> None:
    project = sample_repo(tmp_path)
    event_log_path = tmp_path / "run.jsonl"
    client = FakeClient(
        [
            FakeResponse([tool_use_block("tu_1", "read_file", {"path": "calc.py"})], "tool_use"),
            FakeResponse(
                [
                    tool_use_block(
                        "tu_2",
                        "apply_patch",
                        {"path": "calc.py", "diff": make_diff("calc.py", BEFORE, AFTER)},
                    )
                ],
                "tool_use",
            ),
            FakeResponse([text_block("Done.")], "end_turn"),
        ]
    )

    run_task("Add a docstring.", project, client=client, event_log_path=event_log_path)

    assert event_log_path.exists()
    assert len(event_log_path.read_text().splitlines()) > 0


# ---------------------------------------------------------------------------
# Requirement: a hit budget is reported, not silently exceeded
# ---------------------------------------------------------------------------


class RepeatingCommandClient:
    """A model that just keeps running the same harmless command forever."""

    def __init__(self) -> None:
        self.messages = self
        self.calls: list = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(
            [tool_use_block(f"tu_{len(self.calls)}", "run_command", {"cmd": "true"})],
            "tool_use",
        )


def test_task_mode_stops_cleanly_and_reports_when_budget_is_exceeded(tmp_path) -> None:
    project = sample_repo(tmp_path)

    summary = run_task(
        "Do something that never finishes.",
        project,
        client=RepeatingCommandClient(),
        max_steps=3,
        max_cost_usd=None,
        max_wall_clock_seconds=None,
    )

    assert summary.status == "BUDGET_EXCEEDED"
    assert summary.budget_exceeded is True
    # Reports what was actually done, rather than nothing.
    assert len(summary.commands_run) >= 1
    # The file was never touched by this task — reported as such, not
    # claimed as a success.
    assert summary.files_changed == []
    assert summary.final_answer is None


# ---------------------------------------------------------------------------
# format_summary
# ---------------------------------------------------------------------------


def test_format_summary_reports_budget_exceeded_prominently() -> None:
    summary = TaskSummary(
        status="BUDGET_EXCEEDED",
        final_answer=None,
        files_changed=[],
        commands_run=[{"cmd": "true", "returncode": 0}],
        total_input_tokens=100,
        total_output_tokens=20,
        total_cost_usd=0.01,
        budget_exceeded=True,
    )
    rendered = format_summary(summary)
    assert "BUDGET_EXCEEDED" in rendered
    assert "stopped" in rendered.lower()
    assert "(none)" in rendered  # no files changed
    assert "true" in rendered
    assert "$0.0100" in rendered


def test_format_summary_lists_files_and_commands() -> None:
    summary = TaskSummary(
        status="COMPLETE",
        final_answer="All done.",
        files_changed=["a.py", "b.py"],
        commands_run=[{"cmd": "pytest -q", "returncode": 0}, {"cmd": "lint", "returncode": 1}],
        total_input_tokens=10,
        total_output_tokens=5,
        total_cost_usd=0.001,
        budget_exceeded=False,
    )
    rendered = format_summary(summary)
    assert "a.py" in rendered and "b.py" in rendered
    assert "pytest -q  [ok]" in rendered
    assert "lint  [exit 1]" in rendered
    assert "All done." in rendered


# ---------------------------------------------------------------------------
# CLI argument parsing and wiring
# ---------------------------------------------------------------------------


def test_cli_parses_do_subcommand_with_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["do", "fix the bug"])
    assert args.command == "do"
    assert args.task == "fix the bug"
    assert args.project_root == "."
    assert args.optimize is True
    assert args.router_settings is None


def test_cli_no_optimize_flag() -> None:
    parser = build_parser()
    args = parser.parse_args(["do", "task", "--no-optimize"])
    assert args.optimize is False


def test_cli_main_invokes_run_task_and_prints_summary(tmp_path, monkeypatch, capsys) -> None:
    project = sample_repo(tmp_path)
    captured_kwargs = {}

    def fake_run_task(task_description, project_root, **kwargs):
        captured_kwargs["task_description"] = task_description
        captured_kwargs["project_root"] = project_root
        captured_kwargs.update(kwargs)
        return TaskSummary(
            status="COMPLETE",
            final_answer="ok",
            files_changed=["calc.py"],
            commands_run=[],
            total_input_tokens=1,
            total_output_tokens=1,
            total_cost_usd=0.0001,
            budget_exceeded=False,
        )

    monkeypatch.setattr("agentmeshai.cli.run_task", fake_run_task)

    exit_code = main(
        [
            "do",
            "add a docstring",
            "--project-root",
            str(project),
            "--max-cost",
            "0.50",
            "--no-optimize",
        ]
    )

    assert exit_code == 0
    assert captured_kwargs["task_description"] == "add a docstring"
    assert captured_kwargs["project_root"] == str(project)
    assert captured_kwargs["max_cost_usd"] == 0.50
    assert captured_kwargs["context_optimizer"] is None
    assert captured_kwargs["router"] is None
    assert captured_kwargs["confine_command_paths"] is False  # off unless asked for
    out = capsys.readouterr().out
    assert "Status: COMPLETE" in out
    assert "calc.py" in out


def test_cli_confine_command_paths_flag_reaches_run_task(tmp_path, monkeypatch) -> None:
    project = sample_repo(tmp_path)
    captured_kwargs = {}

    def fake_run_task(task_description, project_root, **kwargs):
        captured_kwargs.update(kwargs)
        return TaskSummary(
            status="COMPLETE",
            final_answer="ok",
            files_changed=[],
            commands_run=[],
            total_input_tokens=1,
            total_output_tokens=1,
            total_cost_usd=0.0001,
            budget_exceeded=False,
        )

    monkeypatch.setattr("agentmeshai.cli.run_task", fake_run_task)

    main(["do", "task", "--project-root", str(project), "--confine-command-paths"])

    assert captured_kwargs["confine_command_paths"] is True


def test_cli_main_returns_nonzero_when_not_complete(monkeypatch) -> None:
    def fake_run_task(task_description, project_root, **kwargs):
        return TaskSummary(
            status="BUDGET_EXCEEDED",
            final_answer=None,
            files_changed=[],
            commands_run=[],
            total_input_tokens=0,
            total_output_tokens=0,
            total_cost_usd=0.0,
            budget_exceeded=True,
        )

    monkeypatch.setattr("agentmeshai.cli.run_task", fake_run_task)

    exit_code = main(["do", "task"])

    assert exit_code == 1


def test_cli_enables_router_from_settings_file(tmp_path, monkeypatch) -> None:
    import json

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps({"default_model": "claude-sonnet-5", "providers": {"anthropic": {}}})
    )
    captured = {}

    def fake_run_task(task_description, project_root, **kwargs):
        captured.update(kwargs)
        return TaskSummary(
            status="COMPLETE",
            final_answer="ok",
            files_changed=[],
            commands_run=[],
            total_input_tokens=0,
            total_output_tokens=0,
            total_cost_usd=0.0,
            budget_exceeded=False,
        )

    monkeypatch.setattr("agentmeshai.cli.run_task", fake_run_task)

    main(["do", "task", "--router-settings", str(settings_path)])

    assert captured["router"] is not None
    assert captured["router"].settings.default_model == "claude-sonnet-5"


# ---------------------------------------------------------------------------
# Project memory (COMPY.md)
# ---------------------------------------------------------------------------


def test_run_task_injects_compy_md_into_the_system_prompt(tmp_path) -> None:
    project = sample_repo(tmp_path)
    (project / "COMPY.md").write_text("Never modify calc.py directly -- it's generated.")
    client = FakeClient([FakeResponse([text_block("noted")], "end_turn")])

    run_task("do nothing", project, client=client)

    system_prompt = client.messages.calls[0]["system"]
    assert "Never modify calc.py directly" in system_prompt
    assert "Project memory (COMPY.md)" in system_prompt


def test_run_task_without_compy_md_sends_the_plain_system_prompt(tmp_path) -> None:
    project = sample_repo(tmp_path)
    client = FakeClient([FakeResponse([text_block("noted")], "end_turn")])

    run_task("do nothing", project, client=client)

    assert "Project memory" not in client.messages.calls[0]["system"]
