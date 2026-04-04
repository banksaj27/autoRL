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
    "  obs[13+N:]    = joint velocities\n"
    "info keys: x_position (float), height (float), forward_velocity (float)\n"
    "action = numpy array of joint torques in [-1, 1]\n\n"
    "Guidelines:\n"
    "- Directly implement the suggested reward components from the spec\n"
    "- Add explicit penalties for each constraint\n"
    "- Include a minimum height check (height > 0.3) to return a large negative "
    "  reward when the robot falls, matching termination_hints\n"
    "- Keep the function numerically stable (clip/clamp as needed)\n"
    "- Return ONLY the Python function. No explanation, no markdown, no backticks."
)


def generate_reward_function(spec: GoalSpec) -> str:
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": spec.to_prompt_block()}],
    )
    code = response.content[0].text.strip()
    if code.startswith("```"):
        code = code.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return code


def parse_reward_function(code: str):
    namespace = {}
    exec(code, namespace)
    return namespace["custom_reward"]
