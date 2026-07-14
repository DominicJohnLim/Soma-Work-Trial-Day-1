"""Thin OpenRouter client shared by the pipeline stages. OpenRouter is OpenAI-
compatible, so we use the openai SDK.

The client is built LAZILY: importing this module never touches OPENROUTER_API_KEY,
so tests (which run with no key and no network) can import it and monkeypatch `chat`
/ `structured` freely. Mirrors corpusgen/llm.py's style, kept tiny.
"""

import json
import os
import threading

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-sonnet-4.5")

_client = None
_client_lock = threading.Lock()


def _get_client() -> OpenAI:
    """Construct the OpenAI client on first use (never at import time). Double-checked
    locking so concurrent callers (the eval runs questions in parallel) build it once.
    The client itself is thread-safe for concurrent requests."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = OpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"],
                )
    return _client


def chat(messages: list[dict], **kw) -> str:
    """Return the model's text for a list of chat messages."""
    resp = _get_client().chat.completions.create(
        model=MODEL, messages=messages,
        temperature=kw.pop("temperature", 0), **kw)
    return resp.choices[0].message.content.strip()


def structured(messages: list[dict], schema: dict) -> dict:
    """Return parsed JSON from the model. Prepends the schema as an instruction and
    asks for a JSON object; tolerant of the model wrapping JSON in prose/code fences.
    """
    messages = [
        {"role": "system",
         "content": "Respond with a single JSON object matching this schema: "
                    + json.dumps(schema)},
        *messages,
    ]
    resp = _get_client().chat.completions.create(
        model=MODEL, messages=messages, temperature=0,
        response_format={"type": "json_object"})
    return _extract_json(resp.choices[0].message.content)


def _extract_json(text: str) -> dict:
    """Parse a JSON object out of the model's reply, tolerant of prose/code-fence wrapping
    OR trailing extra data (some models emit a valid object followed by junk). Returns {}
    when nothing parseable is found, so a malformed reply DEGRADES GRACEFULLY — every caller
    treats an empty/missing object conservatively (drafter abstains, verifier/judge count it
    as unsupported) instead of crashing the pipeline or the whole eval run."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    start = text.find("{") if isinstance(text, str) else -1
    if start != -1:
        # Match the FIRST balanced object, ignoring any trailing extra data after it.
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
    return {}
