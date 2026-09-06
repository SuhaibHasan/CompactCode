"""Real-API benchmark: the same bug-fix task, context optimizer off vs on.

Runs `agent_benchmark_project/` (a small module with two seeded, real bugs
and a 17-test suite) through a real `Agent`, using the real file-editing
and shell tools from Step 1, twice — once with no `ContextOptimizer`, once
with one — and compares real, billed token usage and cost from each run's
own event log. An independent `pytest` re-run (outside the agent) is the
source of truth for whether each arm actually fixed the bug; the agent's
own self-report is not trusted for that.

Needs a live `ANTHROPIC_API_KEY` in the environment — never read from
anywhere else, and never written anywhere by this script.

Usage:
    ANTHROPIC_API_KEY=sk-... python eval/agent_benchmark.py [--max-steps N] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentmeshai.agent import Agent
from agentmeshai.context_compression import ContextOptimizer
from agentmeshai.event_log import EventLog
from agentmeshai.models import AgentConfig, EventType
from agentmeshai.registry import ToolRegistry
from agentmeshai.tools import register_default_tools

FIXTURE_DIR = Path(__file__).parent / "agent_benchmark_project"

GOAL = (
    "This project has a failing test suite. Use run_command to run "
    "`python -m pytest -q` and see the failures. Read the relevant source "
    "file, figure out the bugs from the failure output, and fix them "
    "with apply_patch (read the file first). Then re-run the test suite "
    "with run_command ONE more time to confirm every test passes. The "
    "moment that confirming run reports all tests passed, immediately "
    "give your final answer stating how many tests passed out of how "
    "many — do not run the tests again after that, and do not "
    "re-verify a result you've already seen."
)

SYSTEM_PROMPT = (
    "You are a careful coding agent. You have read_file, write_file, "
    "apply_patch, and run_command tools, sandboxed to the project "
    "directory. Always read a file before patching it. Prefer the "
    "smallest correct fix."
)


def run_pytest(project_dir: Path) -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=project_dir,
        capture_output=True,
        text=True,
    )
    return result.returncode


def summarize_run(event_log_path: Path) -> dict:
    log = EventLog.from_jsonl(event_log_path)
    llm_responses = [
        e
        for e in log.get_events()
        if e.type is EventType.LLM_CALL and e.payload.get("phase") == "response"
    ]
    input_tokens = sum(e.payload.get("input_tokens", 0) for e in llm_responses)
    output_tokens = sum(e.payload.get("output_tokens", 0) for e in llm_responses)
    tool_calls = [
        e.payload["tool_name"] for e in log.get_events() if e.type is EventType.TOOL_CALL
    ]
    compressions = sum(
        1 for e in log.get_events() if e.type is EventType.CONTEXT_COMPRESSION
    )
    return {
        "turns": len(llm_responses),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": log.total_cost_usd,
        "tool_calls": tool_calls,
        "compression_events": compressions,
    }


def run_one_arm(
    label: str,
    use_optimizer: bool,
    client: "anthropic.Anthropic",
    work_dir: Path,
    max_steps: int,
) -> dict:
    project_dir = work_dir / f"project_{label}"
    shutil.copytree(FIXTURE_DIR, project_dir)

    registry = ToolRegistry()
    register_default_tools(registry, project_dir, default_timeout=30.0)

    event_log_path = work_dir / f"run_{label}.jsonl"
    metrics_path = work_dir / f"metrics_{label}.jsonl"
    optimizer = ContextOptimizer(metrics_path=metrics_path) if use_optimizer else None

    config = AgentConfig(
        name="bugfixer",
        model="claude-sonnet-5",
        system_prompt=SYSTEM_PROMPT,
        max_steps=max_steps,
        max_cost_usd=5.0,
        max_wall_clock_seconds=600.0,
        requires_approval_for=[],
    )
    agent = Agent(
        config,
        registry,
        client=client,
        event_log_path=event_log_path,
        context_optimizer=optimizer,
    )

    print(f"\n=== optimizer {label} ===")
    state = agent.run(GOAL)
    print(f"agent status: {state.status.value}")

    tests_pass = run_pytest(project_dir) == 0
    summary = summarize_run(event_log_path)
    summary["label"] = label
    summary["agent_status"] = state.status.value
    summary["tests_pass"] = tests_pass
    print(f"independent pytest re-check: {'PASS' if tests_pass else 'FAIL'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--out", type=Path, default=Path("benchmark_results.json"))
    args = parser.parse_args()

    api_key = os.environ["ANTHROPIC_API_KEY"]
    client = anthropic.Anthropic(api_key=api_key)

    with tempfile.TemporaryDirectory(prefix="agent_benchmark_") as tmp:
        work_dir = Path(tmp)
        results = [
            run_one_arm(label, use_optimizer, client, work_dir, args.max_steps)
            for label, use_optimizer in [("off", False), ("on", True)]
        ]

    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    for r in results:
        print(json.dumps(r, indent=2))

    off, on = results
    if off["total_tokens"] and on["total_tokens"]:
        print(
            f"\nRaw token reduction (on vs off): "
            f"{1 - on['total_tokens'] / off['total_tokens']:.1%}"
        )
    if off["cost_usd"] and on["cost_usd"]:
        print(
            f"Cost reduction (on vs off): "
            f"{1 - on['cost_usd'] / off['cost_usd']:.1%}"
        )

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
