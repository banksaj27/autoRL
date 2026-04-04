from anthropic import Anthropic

from planner import GoalSpec

client = Anthropic()

SYSTEM_PROMPT = (
    "You are an RL reward function engineer. Write a Python reward function "
    "for a PyBullet humanoid walker based on a structured goal specification.\n\n"
    "Function signature: def custom_reward(obs, action, original_reward, info) -> float\n\n"
    "IMPORTANT: original_reward is already a rich, dense per-step reward. Your function "
    "should BUILD ON IT by adding goal-specific shaping. Start with original_reward and "
    "add/subtract terms.\n\n"
    "Observation layout (37-dim vector):\n"
    "  obs[0:3]      = base position (x, y, z). z is height above ground.\n"
    "  obs[3:7]      = base orientation quaternion (qx, qy, qz, qw)\n"
    "  obs[7:10]     = base linear velocity (vx, vy, vz)\n"
    "  obs[10:13]    = base angular velocity (wx, wy, wz)\n"
    "  obs[13:25]    = 12 joint positions\n"
    "  obs[25:37]    = 12 joint velocities\n\n"
    "info dict keys (use these, NOT raw obs indices):\n"
    "  height (float): base z position (~0.9 when fully upright)\n"
    "  head_height (float): world z of the neck/head link (~1.4 when fully upright, ~0.3 when on floor)\n"
    "  uprightness (float): 1.0 = upright, 0.0 = sideways, -1.0 = inverted\n"
    "  forward_velocity (float): velocity in x direction\n"
    "  lateral_velocity (float): velocity in y direction\n"
    "  vertical_velocity (float): velocity in z direction\n"
    "  energy (float): sum of action^2\n"
    "  angular_velocity_mag (float): total body spin\n"
    "  feet_on_ground (int): 0, 1, or 2 feet touching floor\n"
    "  right_foot_contact (bool): right foot on ground\n"
    "  left_foot_contact (bool): left foot on ground\n"
    "  action_smoothness (float): sum of squared action deltas from previous step\n"
    "  joint_vel_magnitude (float): sum of squared joint velocities\n"
    "  symmetry_error (float): how asymmetric left vs right joints are\n"
    "  posture_error (float): deviation from natural standing pose\n"
    "  reward_components (dict): breakdown of original_reward terms\n\n"
    "original_reward already includes:\n"
    "  alive(1.0) + upright(0-3) + height(0-1.2) + foot_contact(0-1)\n"
    "  + posture(0-2) - energy - smoothness - spin - joint_vel - lateral - vertical\n\n"
    "GUIDELINES:\n"
    "- Start with: reward = original_reward\n"
    "- Add goal-specific bonuses/penalties on top\n"
    "- For standing up / maximizing head height: use info['head_height'] directly as a bonus\n"
    "  e.g. reward += 3.0 * info['head_height']  (fully upright ~1.4, on floor ~0.3)\n"
    "  Also heavily reward uprightness and penalize posture_error\n"
    "- For walking: reward forward_velocity, penalize lateral drift, bonus for alternating foot contacts\n"
    "- Keep the function under 25 lines\n"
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
