import json

from anthropic import Anthropic

from planner import GoalSpec

client = Anthropic()

SYSTEM_PROMPT = (
    "You are a critic evaluating whether an RL training run is converging toward a structured goal. "
    "You will receive the goal specification and a history of checkpoint metrics. "
    "Evaluate the trend specifically against the success criteria and constraints.\n\n"
    "Common reward hacking patterns to watch for in a PyBullet humanoid walker:\n"
    "  - Propping itself up with an arm or limb instead of standing upright\n"
    "  - Crawling or sliding instead of walking/standing\n"
    "  - Spinning in place to accumulate velocity reward\n"
    "  - Reward rising steadily but height remaining very low (< 0.6 m)\n\n"
    "If reward is rising but the agent is not actually achieving the objective, call it 'intervene'.\n"
    "If reward has plateaued for 2+ checkpoints, call it 'stuck'.\n\n"
    "Respond ONLY in valid JSON with this exact shape:\n"
    '{"status": "continue"|"intervene"|"stuck", "reasoning": "string", "suggestion": "string"}\n\n'
    "In 'suggestion', give a specific, actionable hint for how the next reward function "
    "should be written to explicitly penalize the hacking behavior and better target the objective."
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
