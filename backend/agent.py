from anthropic import Anthropic

client = Anthropic()

SYSTEM_PROMPT = (
    "You are an RL reward function engineer. Given a goal, write a Python reward function "
    "for BipedalWalker-v3. The function signature must be exactly: "
    "def custom_reward(obs, action, original_reward, info) -> float. "
    "The obs array for BipedalWalker-v3 has 24 dimensions: "
    "[hull_angle, hull_angularVelocity, vel_x, vel_y, hip_joint_1_angle, hip_joint_1_speed, "
    "knee_joint_1_angle, knee_joint_1_speed, leg_1_ground_contact, hip_joint_2_angle, "
    "hip_joint_2_speed, knee_joint_2_angle, knee_joint_2_speed, leg_2_ground_contact, "
    "...10 lidar readings]. "
    "Return ONLY the Python function, no explanation, no markdown, no backticks."
)


def generate_reward_function(goal: str) -> str:
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Goal: {goal}"}],
    )
    code = response.content[0].text.strip()
    if code.startswith("```"):
        code = code.split("\n", 1)[1]
        code = code.rsplit("```", 1)[0].strip()
    return code


def parse_reward_function(code: str):
    namespace = {}
    exec(code, namespace)
    return namespace["custom_reward"]
