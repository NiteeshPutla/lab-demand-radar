"""LLM client: Gemini over REST with structured (JSON-schema) output.

Overload handling: Gemini returns 503/429 when a model is at capacity. Each model gets a few
retries with backoff; if it is still unavailable, the call falls back to the next model in
GEMINI_FALLBACK_MODELS (comma-separated). Results are cached under the model that produced
them, and a cached answer from any model in the chain is reused.

Circuit breaker: once a model has exhausted its retries on capacity errors, it is skipped for
`cooldown` seconds (default 10 min), so one overloaded model costs one slow call per run,
not one per document. Models in cooldown are still tried last, so a call is never refused
without trying everything.
"""

import json
import logging
import os
import time
from collections import Counter

from . import net
from .cache import DiskCache

log = logging.getLogger(__name__)

OVERLOADED = {429, 500, 503, 504}
DEFAULT_FALLBACKS = "gemini-3.5-flash-lite,gemini-2.5-flash"


class LLMError(Exception):
    pass


class GeminiLLM:
    BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key, model="gemini-3.8-flash", *, fallback_models=None, min_interval=4.0,
                 cache=None, retries=3, backoff=3.0, cooldown=600.0, sleep=time.sleep, request=None,
                 clock=time.monotonic):
        self.api_key = api_key
        self.model = model
        if fallback_models is None:
            fallback_models = os.environ.get("GEMINI_FALLBACK_MODELS", DEFAULT_FALLBACKS)
        if isinstance(fallback_models, str):
            fallback_models = [m.strip() for m in fallback_models.split(",")]
        self.models = [model] + [m for m in fallback_models if m and m != model]
        self.min_interval = min_interval  # stay under requests-per-minute limits
        self.cache = cache or DiskCache(None)
        self.retries = retries
        self.backoff = backoff
        self._sleep = sleep
        self._request = request or net.request_json
        self.cooldown = cooldown
        self._clock = clock
        self._down_until = {}  # model -> clock time it may be tried first again
        self._last = 0.0
        self.calls = 0
        self.usage = Counter()  # which model actually answered

    def _order(self):
        now = self._clock()
        up = [m for m in self.models if self._down_until.get(m, 0) <= now]
        down = [m for m in self.models if m not in up]
        return up + down

    def generate_json(self, system, prompt, schema):
        keys = {m: DiskCache.key("gemini", m, system, prompt, schema) for m in self.models}
        for m in self.models:
            cached = self.cache.get(keys[m])
            if cached is not None:
                return cached

        last_error = None
        for m in self._order():
            try:
                result = self._call(m, system, prompt, schema)
            except net.HTTPError as exc:
                if exc.status not in OVERLOADED:
                    raise  # bad key, bad request: falling back won't help
                last_error = exc
                self._down_until[m] = self._clock() + self.cooldown
                log.warning("%s unavailable (HTTP %s); skipping it for %.0f min, trying next model",
                            m, exc.status, self.cooldown / 60)
                continue
            except LLMError as exc:
                last_error = exc
                log.warning("%s returned unusable output (%s); trying next model", m, exc)
                continue
            self._down_until.pop(m, None)
            if m != self.model:
                log.info("Answered by fallback model %s", m)
            self.usage[m] += 1
            self.cache.set(keys[m], result)
            return result
        raise last_error or LLMError("no model available")

    def _call(self, model, system, prompt, schema):
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        self._throttle()
        payload = self._request(
            "POST", f"{self.BASE}/{model}:generateContent",
            headers={"x-goog-api-key": self.api_key}, json_body=body, timeout=180,
            retries=self.retries, backoff=self.backoff,
        )
        self.calls += 1
        return parse_gemini(payload)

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
    # Thinking models can return thought parts; keep only the answer text.
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not text:
        raise LLMError(f"no text (finishReason={cand.get('finishReason')})")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON: {exc}") from None