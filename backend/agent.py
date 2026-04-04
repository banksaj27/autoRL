from anthropic import Anthropic

from planner import GoalSpec

client = Anthropic()

SYSTEM_PROMPT = (
    "You are an RL reward function engineer. Write a Python reward function "
    "for a PyBullet humanoid walker based on a structured goal specification. "
    "The function signature must be exactly: "
    "def custom_reward(obs, action, original_reward, info) -> float\n\n"
    "Observation layout:\n"
    "  obs[0:3]      = base position (x, y, z)\n"
    "  obs[3:7]      = base orientation (quaternion x, y, z, w)\n"
    "  obs[7:10]     = base linear velocity (vx, vy, vz)\n"
    "  obs[10:13]    = base angular velocity\n"
    "  obs[13:13+N]  = joint positions\n"
    "  obs[13+N:]    = joint velocities\n\n"
    "info keys: x_position (float), height (float), forward_velocity (float), "
    "lateral_velocity (float), uprightness (float, 1.0 = perfectly upright, "
    "-1.0 = upside down), energy (float, sum of squared actions), "
    "angular_velocity_mag (float)\n"
    "action = numpy array of joint torques in [-1, 1]\n\n"
    "CRITICAL GUIDELINES for a working reward:\n"
    "- The reward will be normalized by VecNormalize, so absolute scale doesn't "
    "  matter — what matters is the RELATIVE magnitude between terms\n"
    "- Make the PRIMARY objective (e.g. forward velocity) the DOMINANT term\n"
    "- Stability/height bonuses should be small multipliers or gating factors, "
    "  NOT additive constants — a large constant like '+5 for being alive' "
    "  drowns out the learning signal\n"
    "- Use info dict values directly when available instead of re-deriving from obs\n"
    "- Add a small action energy penalty (e.g. -0.01 * info['energy']) to "
    "  encourage smooth motion\n"
    "- For fall penalty: return -1.0 if info['height'] < 0.3\n"
    "- Keep it simple: 3-5 terms max. Complex rewards confuse PPO.\n\n"
    "Return ONLY the Python function. No explanation, no markdown, no backticks."
)


def generate_reward_function(spec: GoalSpec, history: list[dict] | None = None) -> str:
    """Generate a reward function from a goal spec.

    Args:
        spec: The structured goal specification.
        history: Optional list of previous attempts, each a dict with keys
                 'code' (the reward function source) and 'failure_reason'
                 (why it didn't work, from the critic).
    """
    user_content = spec.to_prompt_block()

    if history:
        user_content += "\n\n--- PREVIOUS ATTEMPTS (do NOT repeat these mistakes) ---\n"
        for i, attempt in enumerate(history, 1):
            user_content += f"\nAttempt {i}:\n```python\n{attempt['code']}\n```\n"
            user_content += f"Why it failed: {attempt['failure_reason']}\n"
        user_content += (
            "\nWrite a NEW reward function that fixes these issues. "
            "Do not repeat the same structure if it already failed."
        )

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    code = response.content[0].text.strip()
    if code.startswith("```"):
        code = code.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return code


def parse_reward_function(code: str):
    namespace = {}
    exec(code, namespace)
    return namespace["custom_reward"]
