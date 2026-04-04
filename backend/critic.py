import json

from anthropic import Anthropic

from planner import GoalSpec

client = Anthropic()

SYSTEM_PROMPT = (
    "You are a critic evaluating whether an RL training run is converging toward a structured goal. "
    "You will receive the goal specification — including the objective, concrete success criteria, "
    "and constraints — along with a history of checkpoint metrics. "
    "Evaluate the metrics trend specifically against the success criteria and constraints. "
    "\n\nRespond ONLY in valid JSON with this exact shape:\n"
    '{"status": "continue"|"intervene"|"stuck", "reasoning": "string", "suggestion": "string"}\n\n'
    "Status meanings:\n"
    "  continue   = metrics trend suggests the agent is making real progress toward the success criteria\n"
    "  intervene  = reward is rising but the agent likely satisfies the reward without meeting the "
    "               objective (reward hacking) or is violating a constraint — rewrite the reward function\n"
    "  stuck      = no meaningful improvement across the last 2+ checkpoints — rewrite the reward function\n\n"
    "In 'suggestion', give a specific, actionable hint for how the next reward function "
    "should be written differently to better target the success criteria."
)


def evaluate_checkpoint(spec: GoalSpec, metrics_history: list) -> dict:
    goal_context = (
        f"Objective: {spec.objective}\n"
        f"Success criteria:\n" + "\n".join(f"  - {c}" for c in spec.success_criteria) + "\n"
        f"Constraints:\n" + "\n".join(f"  - {c}" for c in spec.constraints)
    )
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"{goal_context}\n\nMetrics history (timestep → mean_reward):\n{json.dumps(metrics_history, indent=2)}",
            }
        ],
    )
    text = response.content[0].text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)
