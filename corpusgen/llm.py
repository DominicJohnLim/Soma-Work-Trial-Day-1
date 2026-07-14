"""Thin OpenRouter client. OpenRouter is OpenAI-compatible, so we use the openai SDK."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-4.5")

_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def render(system: str, user: str) -> str:
    """Return the model's text completion for a system+user prompt."""
    resp = _client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0,
    )
    return resp.choices[0].message.content.strip()
