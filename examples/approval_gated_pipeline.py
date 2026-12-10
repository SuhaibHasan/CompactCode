"""A pipeline with one node gated behind human approval, and how to resume it.

Run this to see the shape; it needs ANTHROPIC_API_KEY to make real calls and
a model that actually decides to call send_email (steer it with the prompt,
or swap in your own gated tool).

    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/approval_gated_pipeline.py

Two calls matter here:

1. orchestrator.run(...) — the "draft" node can freely search the web, but
   the moment it tries to call send_email, the run pauses. It does NOT
   raise, deadlock, or execute the tool; the node's RunState comes back with
   status=WAITING_APPROVAL and the tool never ran.

2. orchestrator.resume(...) — a human (or your own review UI, reading
   approval_manager.list_pending()) decides yes or no, and the run picks up
   exactly where it paused, rebuilding the conversation from the event log
   rather than from anything held in memory.
"""

from agentmeshai.event_log import EventLog
from agentmeshai.guardrails import ApprovalManager
from agentmeshai.models import AgentConfig, RunStatus, ToolSchema
from agentmeshai.orchestrator import Orchestrator, TaskNode
from agentmeshai.registry import ToolRegistry


def send_email(to: str, body: str) -> str:
    """The action a human must sign off on before it runs."""
    return f"sent to {to}: {body[:40]}..."


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSchema(
            name="send_email",
            description="Send an email to a recipient.",
            params={
                "to": {"type": "string"},
                "body": {"type": "string"},
            },
            required=["to", "body"],
        ),
        send_email,
    )
    return registry


def build_graph() -> Orchestrator:
    # One ApprovalManager shared by every agent in the orchestration: it is
    # the single queue a reviewer works from, across however many nodes
    # pause, not one queue per node.
    approval_manager = ApprovalManager()

    orchestrator = Orchestrator(approval_manager=approval_manager)
    orchestrator.add_task(
        TaskNode(
            id="draft",
            agent_config=AgentConfig(
                name="draft",
                model="claude-opus-5",
                system_prompt=(
                    "Draft a short email confirming a meeting, then send it "
                    "with send_email."
                ),
                max_steps=5,
                max_cost_usd=0.50,
                max_wall_clock_seconds=60.0,
                # This is the whole feature: naming a tool here means the
                # agent can still ASK to call it, but SafeToolExecutor
                # refuses to run it directly — see registry.requires_approval.
                requires_approval_for=["send_email"],
            ),
            goal_template="Send a meeting confirmation to alice@example.com.",
        )
    )
    return orchestrator, approval_manager


def main() -> None:
    orchestrator, approval_manager = build_graph()
    registry = build_registry()

    # A shared log the pipeline can be resumed against later — required,
    # not optional, for resume(): it is how the paused conversation gets
    # rebuilt.
    log = EventLog(run_id="approval-demo")
    results = orchestrator.run(registry, event_log=log)

    draft = results["draft"]
    if draft.status is not RunStatus.WAITING_APPROVAL:
        print(f"draft finished without pausing: {draft.status.value}")
        return

    print("Paused. Pending approvals across the whole orchestration:")
    for pending in approval_manager.list_pending():
        print(f"  run={pending.run_id} tool={pending.tool_name} "
              f"params={pending.params}")

    # In a real system this decision comes from a human via your own
    # review UI, reading the same approval_manager.list_pending() above.
    decision = True

    resumed = orchestrator.resume(
        results,
        registry,
        {"draft": decision},
        event_log=log,
        resolver_notes={"draft": "looks fine, approved by demo"},
    )

    print(f"\nAfter resume: status={resumed['draft'].status.value}")
    print(f"final answer: {resumed['draft'].final_answer}")


if __name__ == "__main__":
    main()
