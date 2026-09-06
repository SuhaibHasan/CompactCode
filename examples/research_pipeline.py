"""Three-agent research pipeline: research -> analyze -> write.

This is what a user actually writes to run multi-agent orchestration with
agentmeshai — no mocking, no test scaffolding. It needs a real
ANTHROPIC_API_KEY in the environment to run for real:

    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/research_pipeline.py

Three agents run as a DAG:

    research  (no dependencies)
       |
       v
    analyze  (depends on research)
       |
       v
    write    (depends on analyze)

Each node's goal can reference {node_id.output} to pull in an upstream
node's answer. The orchestrator runs the graph, and — because every agent
shares one event log — the whole multi-agent execution is a single ordered,
replayable recording, not three separate ones.
"""

from agentmeshai.agent import Agent
from agentmeshai.guardrails import BudgetGuard
from agentmeshai.models import AgentConfig, RunStatus, ToolSchema
from agentmeshai.orchestrator import Orchestrator, TaskNode
from agentmeshai.registry import ToolRegistry


# ---------------------------------------------------------------------------
# 1. Give the agents something to do.
#
# A ToolRegistry is shared across every node in the graph — register once,
# every agent in the DAG sees the same tools. Here it's one search tool; a
# real deployment would hit a real search API instead of returning a
# canned string.
# ---------------------------------------------------------------------------


def search_web(query: str) -> str:
    """Stand-in for a real search call — replace with your own client."""
    return f"[search results for {query!r} would appear here]"


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSchema(
            name="search_web",
            description="Search the web for a query and return results.",
            params={
                "query": {"type": "string", "description": "The search query."}
            },
            required=["query"],
        ),
        search_web,
    )
    return registry


# ---------------------------------------------------------------------------
# 2. Configure one agent per node.
#
# AgentConfig is per-node, not global: each stage can run a different model,
# a different system prompt, and its own budget ceiling. Cost and step
# limits here are per-agent — set a global ceiling on the Orchestrator
# itself (step 4) to cap the whole pipeline.
# ---------------------------------------------------------------------------


def agent_config(name: str, system_prompt: str) -> AgentConfig:
    return AgentConfig(
        name=name,
        model="claude-opus-5",
        system_prompt=system_prompt,
        max_steps=6,
        max_cost_usd=0.50,
        max_wall_clock_seconds=120.0,
        requires_approval_for=[],  # no gated tools in this pipeline
    )


# ---------------------------------------------------------------------------
# 3. Build the graph.
#
# depends_on controls both execution order and data flow: "analyze" will
# not start until "research" has a completed, non-error result, and its
# goal_template can only reference {research.output} because it lists
# "research" as a dependency — Orchestrator.validate() rejects a
# placeholder for a node you have not declared a dependency on.
# ---------------------------------------------------------------------------


def build_graph() -> Orchestrator:
    orchestrator = Orchestrator(
        # A ceiling across the WHOLE pipeline, on top of each agent's own.
        # Checked before every model call is dispatched, so a wide fan-out
        # of independent nodes can't blow past it while everyone appears to
        # be individually within budget.
        budget_guard=BudgetGuard(max_cost_usd=2.00),
        # Persist the shared event log to disk. One file, every agent's
        # events interleaved in real execution order — this is what makes
        # the whole multi-agent run replayable later.
        event_log_path="runs/research_pipeline.jsonl",
    )

    orchestrator.add_task(
        TaskNode(
            id="research",
            agent_config=agent_config(
                "research",
                "You are a research assistant. Use search_web to gather "
                "facts. Report your findings concisely.",
            ),
            goal_template="Research the current state of multi-agent LLM frameworks.",
        )
    )

    orchestrator.add_task(
        TaskNode(
            id="analyze",
            agent_config=agent_config(
                "analyze",
                "You are an analyst. Identify the strongest patterns and "
                "gaps in the research you are given.",
            ),
            goal_template=(
                "Analyze these research findings and identify the three "
                "most important gaps:\n\n{research.output}"
            ),
            depends_on=["research"],
        )
    )

    orchestrator.add_task(
        TaskNode(
            id="write",
            agent_config=agent_config(
                "write",
                "You are a technical writer. Turn analysis into a short, "
                "clear summary for an engineering audience.",
            ),
            goal_template=(
                "Write a 3-paragraph summary based on this analysis:\n\n"
                "{analyze.output}"
            ),
            depends_on=["analyze"],
        )
    )

    return orchestrator


# ---------------------------------------------------------------------------
# 4. Run it and read the results.
# ---------------------------------------------------------------------------


def main() -> None:
    orchestrator = build_graph()
    registry = build_registry()

    # Raises before any agent runs if the graph has a cycle or a dangling
    # reference — cheap to call explicitly if you want that checked before
    # committing to a (possibly expensive) run.
    orchestrator.validate()

    results = orchestrator.run(registry, run_id="research-pipeline-demo")

    for node_id in ("research", "analyze", "write"):
        state = results.get(node_id)
        if state is None:
            # Never dispatched — an upstream dependency didn't COMPLETE
            # (it failed, paused for approval, or the graph's budget ran
            # out before this node's turn).
            print(f"[{node_id}] did not run")
            continue

        print(f"[{node_id}] status={state.status.value} "
              f"cost=${state.total_cost_usd:.4f}")

        if state.status is RunStatus.COMPLETE:
            print(f"  -> {state.final_answer}\n")
        elif state.status is RunStatus.WAITING_APPROVAL:
            print("  -> paused for approval; see resume_after_approval.py\n")
        else:
            print(f"  -> {state.events[-1].payload}\n")


if __name__ == "__main__":
    main()
