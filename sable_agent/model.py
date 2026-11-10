"""
sable_agent/model.py
LLM backend adapters. The runtime only ever sees `Backend.generate()` —
swapping Ollama for llama.cpp (or the scripted FakeBackend in tests)
touches nothing else.

Every backend exposes a `fingerprint`: a stable identifier of the exact
weights answering. It lands in every WorkProduct and AUDIT event, so a
model swap is visible in the track record (open-weights reproducibility).
"""
from __future__ import annotations
import json
import logging
from typing import Optional, Protocol

import requests

log = logging.getLogger(__name__)

OLLAMA_BASE = "http://localhost:11434"


class Backend(Protocol):
    fingerprint: str
    def generate(self, system: str, messages: list[dict]) -> dict: ...


class OllamaBackend:
    """
    Talks to a local Ollama server. temperature=0, thinking disabled,
    JSON-only responses (Ollama's format=json constrains decoding).
    """

    def __init__(self, model: str, base: str = OLLAMA_BASE, timeout: float = 180.0):
        self.model   = model
        self.base    = base
        self.timeout = timeout
        self.fingerprint = self._resolve_fingerprint()

    def _resolve_fingerprint(self) -> str:
        try:
            r = requests.post(f"{self.base}/api/show",
                              json={"model": self.model}, timeout=10)
            r.raise_for_status()
            d = r.json()
            digest = (d.get("details", {}) or {}).get("digest") or d.get("digest", "")
            if not digest:
                # fall back to the tag list, which always carries digests
                tags = requests.get(f"{self.base}/api/tags", timeout=10).json()
                for m in tags.get("models", []):
                    if m.get("name") == self.model or m.get("model") == self.model:
                        digest = m.get("digest", "")
                        break
            return f"{self.model}@{digest[:19]}" if digest else self.model
        except Exception as e:
            log.warning(f"Could not resolve model digest: {e}")
            return self.model

    def generate(self, system: str, messages: list[dict]) -> dict:
        r = requests.post(f"{self.base}/api/chat", json={
            "model":    self.model,
            "messages": [{"role": "system", "content": system}] + messages,
            "stream":   False,
            "format":   "json",
            "think":    False,
            "options":  {"temperature": 0, "num_ctx": 16384},
        }, timeout=self.timeout)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # one retry with an explicit correction turn
            retry = messages + [
                {"role": "assistant", "content": content},
                {"role": "user", "content":
                 "That was not valid JSON. Respond with ONLY the JSON object."},
            ]
            r2 = requests.post(f"{self.base}/api/chat", json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}] + retry,
                "stream": False, "format": "json", "think": False,
                "options": {"temperature": 0, "num_ctx": 16384},
            }, timeout=self.timeout)
            r2.raise_for_status()
            return json.loads(r2.json()["message"]["content"])


class FakeBackend:
    """Scripted backend for deterministic tests. Pops responses in order."""

    def __init__(self, responses: list[dict]):
        self.responses   = list(responses)
        self.calls: list = []            # (system, messages) per call, for assertions
        self.fingerprint = "fake@test"

    def generate(self, system: str, messages: list[dict]) -> dict:
        self.calls.append((system, messages))
        if not self.responses:
            raise RuntimeError("FakeBackend exhausted")
        return self.responses.pop(0)
