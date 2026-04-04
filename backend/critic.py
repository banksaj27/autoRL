import json

from anthropic import Anthropic

from planner import GoalSpec

client = Anthropic()

SYSTEM_PROMPT = (
    "You are a critic evaluating whether an RL training run is converging toward a goal. "
    "You receive the goal specification and a history of checkpoint data with BEHAVIORAL "
    "metrics — not just reward, but actual physical measurements of what the robot is doing.\n\n"
    "Key metrics to evaluate:\n"
    "- forward_velocity: is the robot actually moving? mean > 0.5 is decent, > 1.0 is good\n"
    "- x_position: is the robot displacing forward over the episode?\n"
    "- height: is the robot staying upright? should be ~0.8-1.2 for humanoid\n"
    "- uprightness: 1.0 = upright, <0.5 = falling. critical stability indicator\n"
    "- episode_length: short episodes (<200 steps) usually mean the robot is falling over\n"
    "- energy: very high energy with no movement = flailing. low energy with no movement = frozen\n\n"
    "Respond ONLY in valid JSON with this exact shape:\n"
    '{"status": "continue"|"intervene"|"stuck", "reasoning": "string", "suggestion": "string"}\n\n'
    "Status meanings:\n"
    "  continue   = behavioral metrics show the robot is making real physical progress\n"
    "  intervene  = reward is rising but behavioral metrics show the robot is NOT achieving "
    "the objective (e.g. reward up but forward_velocity ~0, or robot is flailing/reward hacking)\n"
    "  stuck      = no meaningful behavioral improvement across last 2+ checkpoints\n\n"
    "'suggestion' must be a specific, actionable instruction for rewriting the reward function. "
    "Reference exact info dict keys and propose concrete coefficient changes."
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
                "content": f"{goal_context}\n\nCheckpoint history:\n{json.dumps(metrics_history, indent=2)}",
            }
        ],
    )
    text = response.content[0].text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)
