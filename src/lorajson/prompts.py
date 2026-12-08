"""Prompt construction shared by training and eval."""

import json

SYSTEM = (
    "Extract the job posting as a JSON object with keys: title (string), "
    "company (string), location (string), remote (one of: onsite, hybrid, "
    "remote), salary (string or null), skills (list of strings). "
    "Reply with only the JSON object."
)


def render_prompt(tokenizer, text: str) -> str:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)


def render_completion(gold: dict) -> str:
    return json.dumps(gold, separators=(", ", ": "))
