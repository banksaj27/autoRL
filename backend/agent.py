from anthropic import Anthropic

from planner import GoalSpec

client = Anthropic()

SYSTEM_PROMPT = (
    "You are an RL reward function engineer. Write a Python reward function "
    "for a PyBullet humanoid walker based on a structured goal specification.\n\n"
    "Function signature: def custom_reward(obs, action, original_reward, info) -> float\n\n"
    "Observation layout:\n"
    "  obs[0:3]      = base position (x, y, z). z is height above ground.\n"
    "  obs[3:7]      = base orientation quaternion (qx, qy, qz, qw)\n"
    "  obs[7:10]     = base linear velocity (vx, vy, vz)\n"
    "  obs[10:13]    = base angular velocity (wx, wy, wz)\n"
    "  obs[13:13+N]  = joint positions for each controllable joint\n"
    "  obs[13+N:]    = joint velocities\n\n"
    "info dict keys:\n"
    "  height (float): base z position\n"
    "  uprightness (float): 1.0 = perfectly upright, 0.0 = sideways, -1.0 = inverted\n"
    "  forward_velocity (float): velocity in x direction\n"
    "  lateral_velocity (float): velocity in y direction\n"
    "  energy (float): sum of action^2, measures how much the motors are working\n"
    "  angular_velocity_mag (float): magnitude of angular velocity vector\n\n"
    "original_reward already contains: alive_bonus(1.0) + uprightness*2 + height_bonus - energy_penalty\n\n"
    "CRITICAL GUIDELINES:\n"
    "- The robot starts at height=1.0 and falls quickly if not actively controlled\n"
    "- The FIRST PRIORITY is always staying upright (info['uprightness'] close to 1.0)\n"
    "- The SECOND PRIORITY is maintaining height (info['height'] above 0.5)\n"
    "- Only AFTER the robot can stay upright should forward motion be rewarded\n"
    "- ALWAYS penalize excessive angular velocity (spinning/flailing): -0.1 * info['angular_velocity_mag']\n"
    "- ALWAYS penalize high energy usage to discourage spastic motions: -0.01 * info['energy']\n"
    "- Use info dict values, not raw obs indices, for readable code\n"
    "- Keep the function SHORT (under 20 lines) and numerically stable\n"
    "- Return ONLY the Python function. No explanation, no markdown, no backticks."
)


def generate_reward_function(
    spec: GoalSpec,
    prior_failures: list | None = None,
    max_retries: int = 3,
) -> str:
    """Generate a reward function for the given spec.

    Args:
        spec: Structured goal specification.
        prior_failures: List of dicts with keys 'code' and 'failure_reason' from
                        previous attempts that the critic rejected. Claude uses these
                        to avoid repeating the same mistakes.
        max_retries: How many syntax-error retries to allow per attempt.
    """
    user_content = spec.to_prompt_block()
    if prior_failures:
        history_block = "\n\n---\nPREVIOUS REWARD FUNCTIONS THAT FAILED (do not repeat these mistakes):\n"
        for i, f in enumerate(prior_failures, 1):
            history_block += f"\nAttempt {i} failure reason: {f.get('failure_reason', '')}\n"
            history_block += f"Failed code:\n{f.get('code', '')}\n"
        user_content += history_block

    messages = [{"role": "user", "content": user_content}]
    last_err = None
    for attempt in range(max_retries):
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        code = response.content[0].text.strip()
        if code.startswith("```"):
            code = code.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        try:
            compile(code, "<reward_fn>", "exec")
            return code
        except SyntaxError as e:
            last_err = e
            # Feed the error back so Claude can self-correct
            messages = messages + [
                {"role": "assistant", "content": code},
                {
                    "role": "user",
                    "content": (
                        f"That code has a SyntaxError: {e}. "
                        "Fix it and return ONLY the corrected Python function, "
                        "no markdown, no backticks."
                    ),
                },
            ]
    raise ValueError(f"Failed to generate valid reward function after {max_retries} attempts: {last_err}")


def parse_reward_function(code: str):
    namespace = {}
    exec(code, namespace)  # noqa: S102
    if "custom_reward" not in namespace:
        raise ValueError("Generated code does not define 'custom_reward'")
    return namespace["custom_reward"]
