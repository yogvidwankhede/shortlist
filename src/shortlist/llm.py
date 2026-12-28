"""Local model calls through Ollama. No API key, no cost, nothing leaves the machine."""
import json
import re
import urllib.request

URL = "http://localhost:11434/api/chat"


def unfence(reply: str) -> str:
    """Remove a Markdown code fence that wraps the whole reply."""
    match = re.fullmatch(r"\s*```[a-z]*\n(.*?)\n?```\s*", reply, re.DOTALL)
    return match[1] if match else reply


def ollama(model: str, system: str, user: str, schema: dict) -> str:
    """One deterministic reply (temperature 0, fixed seed).

    `format` is sent, but Ollama does not enforce it for every model with thinking off (qwen3.5 ignores
    it), so prompts must spell out the reply shape and callers must validate.
    """
    body = {"model": model, "stream": False, "think": False, "format": schema,
            "options": {"temperature": 0, "seed": 13, "num_ctx": 4096, "num_predict": 512},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return unfence(json.load(response)["message"]["content"])


def block(tag: str, text: str, limit: int = 4000) -> str:
    """Wrap untrusted text so it cannot close its own block."""
    return f"<{tag}>\n{text[:limit].replace('<', '‹').replace('>', '›')}\n</{tag}>"
