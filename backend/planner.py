import json
from dataclasses import dataclass, asdict

from anthropic import Anthropic

client = Anthropic()

SYSTEM_PROMPT = (
    "You are an RL task planner for a PyBullet humanoid walker. "
    "Given a free-form training goal, decompose it into structured components "
    "that will guide reward function design and critic evaluation. "
    "\n\nEnvironment context:\n"
    "obs[0:3] = base position (x, y, z)\n"
    "obs[3:7] = base orientation (quaternion x, y, z, w)\n"
    "obs[7:10] = base linear velocity (vx, vy, vz)\n"
    "obs[10:13] = base angular velocity\n"
    "obs[13:13+N] = joint positions, obs[13+N:13+2N] = joint velocities\n"
    "info dict keys: x_position (float), height (float), forward_velocity (float), "
    "lateral_velocity (float), uprightness (float, 1.0=upright), "
    "energy (float, sum of action^2), angular_velocity_mag (float)\n"
    "action = numpy array of joint torques in [-1, 1]\n"
    "\nRespond ONLY with valid JSON matching this exact shape:\n"
    "{\n"
    '  "objective": "one-sentence description of the core desired behavior",\n'
    '  "success_criteria": ["concrete measurable outcome 1", "..."],\n'
    '  "constraints": ["behavior to penalize or avoid 1", "..."],\n'
    '  "reward_components": ["specific reward term with obs/info reference 1", "..."],\n'
    '  "termination_hints": ["early termination condition 1", "..."]\n'
    "}\n"
    "Be specific — reference actual obs indices or info keys where applicable. "
    "reward_components should be actionable Python-level hints, e.g. "
    "'info[\"forward_velocity\"] * 2.0 as primary term' or "
    "'penalize abs(obs[1]) to keep y-position near zero'."
)


@dataclass
class GoalSpec:
    raw_goal: str
    objective: str
    success_criteria: list[str]
    constraints: list[str]
    reward_components: list[str]
    termination_hints: list[str]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_prompt_block(self) -> str:
        lines = [
            f"Objective: {self.objective}",
            "",
            "Success criteria:",
            *[f"  - {c}" for c in self.success_criteria],
            "",
            "Constraints (apply penalties):",
            *[f"  - {c}" for c in self.constraints],
            "",
            "Suggested reward components:",
            *[f"  - {r}" for r in self.reward_components],
            "",
            "Termination hints:",
            *[f"  - {t}" for t in self.termination_hints],
        ]
        return "\n".join(lines)


def analyze_goal(goal: str) -> GoalSpec:
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Goal: {goal}"}],
    )
    text = response.content[0].text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    data = json.loads(text)
    return GoalSpec(
        raw_goal=goal,
        objective=data["objective"],
        success_criteria=data["success_criteria"],
        constraints=data["constraints"],
        reward_components=data["reward_components"],
        termination_hints=data["termination_hints"],
    )
