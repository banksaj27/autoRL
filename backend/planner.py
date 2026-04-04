import json
from dataclasses import dataclass, field
from typing import List

from anthropic import Anthropic

client = Anthropic()

SYSTEM_PROMPT = (
    "You are an RL goal analyst. Given a natural-language training goal for a PyBullet humanoid "
    "walking robot, decompose it into a structured specification.\n\n"
    "Respond ONLY in valid JSON with this exact shape:\n"
    "{\n"
    '  "objective": "one-sentence description of what the agent must achieve",\n'
    '  "success_criteria": ["measurable criterion 1", "measurable criterion 2", ...],\n'
    '  "constraints": ["thing the agent must NOT do 1", "thing the agent must NOT do 2", ...],\n'
    '  "reward_hints": ["specific signal or shaping idea 1", "specific signal or shaping idea 2", ...]\n'
    "}\n\n"
    "success_criteria: 2-4 concrete, measurable conditions that define success.\n"
    "constraints: 1-3 hard constraints the agent must respect (e.g. don't fall, don't flail).\n"
    "reward_hints: 2-4 concrete reward shaping ideas directly usable in a reward function."
)

DECOMPOSE_PROMPT = (
    "You are an RL curriculum designer for a PyBullet humanoid walker robot. "
    "Given a training goal, decompose it into 3-4 ordered sub-tasks that build on each other "
    "from simplest to most complex. Each sub-task is trained independently and in sequence.\n\n"
    "Respond ONLY in valid JSON with this exact shape:\n"
    "{\n"
    '  "tasks": [\n'
    '    {\n'
    '      "id": 1,\n'
    '      "name": "short task name (3-5 words)",\n'
    '      "description": "one sentence: what the agent specifically learns here",\n'
    '      "reward_focus": "2-3 key metrics to optimize, e.g. uprightness, height, forward_velocity",\n'
    '      "reward_hints": ["concrete reward shaping idea 1", "concrete reward shaping idea 2"]\n'
    '    }\n'
    '  ]\n'
    "}\n\n"
    "Rules:\n"
    "- Tasks must be strictly ordered easiest → hardest\n"
    "- Each task must be achievable in isolation (no dependency on other tasks succeeding)\n"
    "- Use only info-dict keys available: height, head_height, uprightness, forward_velocity, "
    "lateral_velocity, energy, angular_velocity_mag, feet_on_ground, action_smoothness, posture_error\n"
    "- 3-4 tasks total, no more"
)


@dataclass
class GoalSpec:
    objective: str
    success_criteria: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    reward_hints: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "objective": self.objective,
            "success_criteria": self.success_criteria,
            "constraints": self.constraints,
            "reward_hints": self.reward_hints,
        }

    def to_prompt_block(self) -> str:
        lines = [
            f"Objective: {self.objective}",
            "",
            "Success criteria:",
            *[f"  - {c}" for c in self.success_criteria],
            "",
            "Constraints:",
            *[f"  - {c}" for c in self.constraints],
            "",
            "Reward shaping hints:",
            *[f"  - {h}" for h in self.reward_hints],
        ]
        return "\n".join(lines)


@dataclass
class SubTask:
    id: int
    name: str
    description: str
    reward_focus: str
    reward_hints: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "reward_focus": self.reward_focus,
            "reward_hints": self.reward_hints,
        }

    def to_focused_spec(self, base_spec: GoalSpec) -> GoalSpec:
        """Create a GoalSpec tightly scoped to this sub-task."""
        return GoalSpec(
            objective=f"{self.name}: {self.description}",
            success_criteria=[f"Optimize primarily for: {self.reward_focus}"],
            constraints=base_spec.constraints,
            reward_hints=self.reward_hints or base_spec.reward_hints[:2],
        )


def decompose_goal(goal: str, spec: GoalSpec) -> list[SubTask]:
    """Break a goal into an ordered list of curriculum sub-tasks."""
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=768,
        system=DECOMPOSE_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Goal: {goal}\nObjective: {spec.objective}",
        }],
    )
    text = response.content[0].text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    data = json.loads(text)
    return [
        SubTask(
            id=t["id"],
            name=t["name"],
            description=t["description"],
            reward_focus=t.get("reward_focus", ""),
            reward_hints=t.get("reward_hints", []),
        )
        for t in data.get("tasks", [])
    ]


def analyze_goal(goal: str) -> GoalSpec:
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Goal: {goal}"}],
    )
    text = response.content[0].text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    data = json.loads(text)
    return GoalSpec(
        objective=data.get("objective", goal),
        success_criteria=data.get("success_criteria", []),
        constraints=data.get("constraints", []),
        reward_hints=data.get("reward_hints", []),
    )
