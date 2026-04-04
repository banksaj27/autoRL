import json
from typing import Optional

from anthropic import Anthropic

from planner import GoalSpec

client = Anthropic()

SYSTEM_PROMPT = (
    "You are a critic evaluating whether an RL training run is converging toward a structured goal. "
    "You will receive the goal specification, a history of checkpoint metrics, and a GIF recording "
    "of the agent's latest episode. Use both the visual evidence AND the metrics trend to evaluate.\n\n"
    "Common reward hacking patterns to watch for in a PyBullet humanoid walker:\n"
    "  - Propping itself up with an arm or limb instead of standing upright on two legs\n"
    "  - Crawling, sliding, or rolling instead of walking/standing\n"
    "  - Spinning in place to accumulate forward velocity reward\n"
    "  - Reward rising steadily but the robot clearly not achieving the stated objective visually\n\n"
    "Trust what you SEE in the GIF over what the reward numbers suggest.\n"
    "If the robot looks like it is hacking the reward (not actually achieving the objective), call it 'intervene'.\n"
    "If reward has plateaued for 2+ checkpoints AND the robot looks stuck, call it 'stuck'.\n"
    "Only call it 'continue' if the robot is visually making genuine progress toward the objective.\n\n"
    "Respond ONLY in valid JSON with this exact shape:\n"
    '{"status": "continue"|"intervene"|"stuck", "reasoning": "string", "suggestion": "string"}\n\n'
    "In 'suggestion', give a specific, actionable hint for how the next reward function "
    "should be written to explicitly penalize the observed hacking behavior and better target the objective."
)


def evaluate_checkpoint(
    spec: GoalSpec,
    metrics_history: list,
    gif_b64: Optional[str] = None,
) -> dict:
    goal_context = (
        f"Objective: {spec.objective}\n"
        "Success criteria:\n" + "\n".join(f"  - {c}" for c in spec.success_criteria) + "\n"
        "Constraints:\n" + "\n".join(f"  - {c}" for c in spec.constraints)
    )
    text_block = {
        "type": "text",
        "text": f"{goal_context}\n\nMetrics history (timestep → mean_reward):\n{json.dumps(metrics_history, indent=2)}\n\nEvaluate the GIF above and decide: continue, intervene, or stuck?",
    }

    if gif_b64:
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/gif",
                    "data": gif_b64,
                },
            },
            text_block,
        ]
    else:
        content = [text_block]

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    text = response.content[0].text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)
