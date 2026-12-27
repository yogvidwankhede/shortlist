"""Local model calls through Ollama. No API key, no cost, nothing leaves the machine."""
import json
import urllib.request

URL = "http://localhost:11434/api/chat"


def ollama(model: str, system: str, user: str, schema: dict) -> str:
    """One structured, deterministic reply (temperature 0, fixed seed)."""
    body = {"model": model, "stream": False, "think": False, "format": schema,
            "options": {"temperature": 0, "seed": 13, "num_ctx": 4096, "num_predict": 512},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["message"]["content"]


def block(tag: str, text: str, limit: int = 4000) -> str:
    """Wrap untrusted text so it cannot close its own block."""
    return f"<{tag}>\n{text[:limit].replace('<', '‹').replace('>', '›')}\n</{tag}>"
