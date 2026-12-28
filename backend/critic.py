import json
from typing import Optional

from anthropic import Anthropic

from planner import GoalSpec

client = Anthropic()

SYSTEM_PROMPT = (
    "You are a critic evaluating whether an RL training run is converging toward a structured goal. "
    "You will receive the goal specification, a history of checkpoint metrics, and a sequence of "
    "JPEG frames sampled evenly across the agent's latest episode (first frame → last frame). "
    "Use both the visual evidence AND the metrics trend to evaluate.\n\n"
    "Common reward hacking patterns to watch for in a PyBullet humanoid walker:\n"
    "  - Propping itself up with an arm or limb instead of standing upright on two legs\n"
    "  - Crawling, sliding, or rolling instead of walking/standing\n"
    "  - Spinning in place to accumulate forward velocity reward\n"
    "  - Reward rising steadily but the robot clearly not achieving the stated objective visually\n\n"
    "IMPORTANT: If the episode is very short (robot falls immediately every time) and the reward "
    "is near zero or negative, that is NOT reward hacking — it means the robot has not learned "
    "anything yet. In that case, call it 'stuck' (if no improvement across checkpoints) or "
    "'continue' (if it's the first checkpoint or reward is slowly improving). Only call "
    "'intervene' if reward is clearly rising while behavior is clearly wrong.\n\n"
    "Respond ONLY in valid JSON with this exact shape:\n"
    '{"status": "continue"|"intervene"|"stuck", "reasoning": "string", "suggestion": "string"}\n\n'
    "In 'suggestion', give a specific, actionable hint for how the next reward function "
    "should be written to better guide the robot toward the objective."
)


def evaluate_checkpoint(
    spec: GoalSpec,
    metrics_history: list,
    critic_frames: Optional[list[dict]] = None,
) -> dict:
    goal_context = (
        f"Objective: {spec.objective}\n"
        "Success criteria:\n" + "\n".join(f"  - {c}" for c in spec.success_criteria) + "\n"
        "Constraints:\n" + "\n".join(f"  - {c}" for c in spec.constraints)
    )
    text_block = {
        "type": "text",
        "text": (
            f"{goal_context}\n\n"
            f"Metrics history (timestep → mean_reward):\n{json.dumps(metrics_history, indent=2)}\n\n"
            "The images above are evenly-spaced JPEG frames from the agent's latest episode, "
            "in chronological order (first → last). They show the full arc of the episode. "
            "Use them to judge whether the robot is making genuine progress or exploiting the reward."
        ),
    }

    if critic_frames:
        image_blocks = [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": frame["data"]},
            }
            for frame in critic_frames
        ]
        content = image_blocks + [text_block]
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
