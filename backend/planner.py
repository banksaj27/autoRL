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
