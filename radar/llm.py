"""LLM client: Gemini over REST with structured (JSON-schema) output."""

import json
import logging
import time

from . import net
from .cache import DiskCache

log = logging.getLogger(__name__)


class LLMError(Exception):
    pass


class GeminiLLM:
    BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key, model="gemini-2.5-flash", *, min_interval=4.0, cache=None,
                 sleep=time.sleep):
        self.api_key = api_key
        self.model = model
        self.min_interval = min_interval  # stay under free-tier requests-per-minute
        self.cache = cache or DiskCache(None)
        self._sleep = sleep
        self._last = 0.0
        self.calls = 0

    def generate_json(self, system, prompt, schema):
        key = DiskCache.key("gemini", self.model, system, prompt, schema)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        last_error = None
        for _ in range(2):  # one retry on malformed JSON
            self._throttle()
            payload = net.request_json(
                "POST", f"{self.BASE}/{self.model}:generateContent",
                headers={"x-goog-api-key": self.api_key}, json_body=body, timeout=120,
            )
            self.calls += 1
            try:
                result = parse_gemini(payload)
            except LLMError as exc:
                last_error = exc
                log.warning("Gemini returned unusable output (%s); retrying once", exc)
                continue
            self.cache.set(key, result)
            return result
        raise last_error

    def _throttle(self):
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            self._sleep(wait)
        self._last = time.monotonic()


def parse_gemini(payload):
    candidates = payload.get("candidates") or []
    if not candidates:
        reason = (payload.get("promptFeedback") or {}).get("blockReason", "no candidates")
        raise LLMError(f"empty response: {reason}")
    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise LLMError(f"no text (finishReason={cand.get('finishReason')})")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON: {exc}") from None
