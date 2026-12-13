"""LLM provider: NVIDIA (OpenAI-compatible API) or Anthropic, chosen by which key is set."""
import os
from pathlib import Path

import httpx

# load .env from the project root (simple KEY=VALUE lines)
_env = Path(__file__).resolve().parent.parent / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

NVIDIA_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "mistralai/mistral-large-4-1t-a52b")
ANTHROPIC_MODEL = os.getenv("RAG_MODEL", "claude-sonnet-5-5")


def provider():
    if os.getenv("NVIDIA_API_KEY"):
        return "nvidia"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def chat(system: str, messages: list[dict], max_tokens: int = 4000) -> str:
    p = provider()
    if p == "nvidia":
        r = httpx.post(NVIDIA_URL, timeout=240, headers={"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}"},
                       json={"model": NVIDIA_MODEL, "temperature": 0.1, "max_tokens": max_tokens,
                             "messages": [{"role": "system", "content": system}] + messages})
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        if not msg.get("content"):
            raise RuntimeError("model returned no answer (ran out of tokens while reasoning)")
        return msg["content"]
    if p == "anthropic":
        import anthropic
        resp = anthropic.Anthropic().messages.create(model=ANTHROPIC_MODEL, max_tokens=max_tokens,
                                                     system=system, messages=messages)
        return "".join(b.text for b in resp.content if b.type == "text")
    raise RuntimeError("no LLM key configured")
