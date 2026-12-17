"""The ``local_vlm`` tier: a vision-language model on the site's own machine, behind an OpenAI-compatible chat
endpoint (vLLM, llama.cpp server, Ollama and the like).

Needs ``RPLAT_LOCAL_VLM_URL`` (the server's base URL, such as ``http://gpu-box:8000/v1``); without it the adapter is
unavailable and its conformance test skips naming that variable. ``RPLAT_LOCAL_VLM_MODEL`` names the model (default
``local``), ``RPLAT_LOCAL_VLM_KEY`` is sent as a bearer token if the server wants one. Never printed or logged.
A reply that is not a chat completion with text is refused, never read as an empty plan.
"""
from __future__ import annotations

import os

from rplat.adapters.planner._model import ModelPlanner
from rplat.slots import register

TIMEOUT_S = 60.0


@register("planner", "local_vlm")
class LocalVLMPlanner(ModelPlanner):
    """A local vision-language model behind an OpenAI-compatible chat endpoint."""

    CAPABILITIES = frozenset({"freeform", "vision"})
    REQUIRES = ("env:RPLAT_LOCAL_VLM_URL",)
    BLOCKS = "the local_vlm planner tier"
    tier = "local_vlm"

    def __init__(self, url: str | None = None, model: str | None = None, timeout_s: float = TIMEOUT_S):
        self.url = (url or os.environ.get("RPLAT_LOCAL_VLM_URL") or "").rstrip("/")
        if not self.url.startswith(("http://", "https://")):
            raise ValueError("local_vlm needs RPLAT_LOCAL_VLM_URL (or url) as an http(s) address")
        self.model = model or os.environ.get("RPLAT_LOCAL_VLM_MODEL") or "local"
        self.timeout_s = float(timeout_s)

    def complete(self, prompt: str, system: str = "") -> str:
        import httpx

        headers = {"content-type": "application/json"}
        key = os.environ.get("RPLAT_LOCAL_VLM_KEY")
        if key:
            headers["authorization"] = f"Bearer {key}"
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        r = httpx.post(f"{self.url}/chat/completions", headers=headers, timeout=self.timeout_s,
                       json={"model": self.model, "messages": messages, "temperature": 0})
        if r.status_code != 200:
            raise RuntimeError(f"local_vlm: the endpoint answered HTTP {r.status_code}")
        try:
            text = r.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError("local_vlm: the reply is not a chat completion") from None
        if not isinstance(text, str):
            raise RuntimeError("local_vlm: the reply has no text")
        return text
