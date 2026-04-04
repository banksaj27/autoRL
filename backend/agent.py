from anthropic import Anthropic

client = Anthropic()

SYSTEM_PROMPT = (
    "You are an RL reward function engineer. Given a goal, write a Python reward function "
    "for a PyBullet humanoid walker. The function signature must be exactly: "
    "def custom_reward(obs, action, original_reward, info) -> float. "
    "The observation array layout is: "
    "obs[0:3] = base position (x, y, z), "
    "obs[3:7] = base orientation (quaternion x, y, z, w), "
    "obs[7:10] = base linear velocity (vx, vy, vz), "
    "obs[10:13] = base angular velocity, "
    "obs[13:13+N] = joint positions for each controllable joint, "
    "obs[13+N:13+2N] = joint velocities. "
    "The info dict contains: x_position (float), height (float), forward_velocity (float). "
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
