import json

from anthropic import Anthropic

client = Anthropic()

SYSTEM_PROMPT = (
    "You are a critic evaluating whether an RL training run is converging toward a goal. "
    "You will receive the goal and a history of checkpoint metrics. Analyze the trend. "
    "Respond ONLY in valid JSON with this exact shape: "
    '{"status": "continue"|"intervene"|"stuck", "reasoning": "string", "suggestion": "string"}. '
    "Status meanings: continue = training is progressing correctly, "
    "intervene = reward is going up but behavior likely wrong (reward hacking), "
    "stuck = no meaningful improvement in last 2+ checkpoints."
)


def evaluate_checkpoint(goal: str, metrics_history: list) -> dict:
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Goal: {goal}\nMetrics history: {json.dumps(metrics_history)}",
            }
        ],
    )
    text = response.content[0].text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0].strip()
    return json.loads(text)
