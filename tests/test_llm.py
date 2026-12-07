import pytest

from radar import net
from radar.cache import DiskCache
from radar.llm import GeminiLLM

OK = {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}


def fake(responses):
    """Request stub: per model, a list of outcomes (an int is an HTTP error status)."""
    calls = []

    def request(method, url, **kw):
        model = url.rsplit("/", 1)[1].split(":")[0]
        calls.append(model)
        outcome = responses[model].pop(0)
        if isinstance(outcome, int):
            raise net.HTTPError(outcome, "overloaded", url)
        return outcome

    return request, calls


def llm(request, cache=None):
    return GeminiLLM("k", "primary", fallback_models="backup,last", min_interval=0,
                     cache=cache, request=request)


def test_overloaded_primary_falls_back_and_caches_under_answering_model(tmp_path):
    request, calls = fake({"primary": [503], "backup": [OK]})
    cache = DiskCache(str(tmp_path))
    client = llm(request, cache)
    assert client.generate_json("s", "p", {}) == {"ok": True}
    assert calls == ["primary", "backup"] and client.usage == {"backup": 1}

    # Second run: served from cache, no network at all.
    request2, calls2 = fake({})
    assert llm(request2, cache).generate_json("s", "p", {}) == {"ok": True}
    assert calls2 == []


def test_non_capacity_errors_do_not_fall_back():
    request, calls = fake({"primary": [400]})
    with pytest.raises(net.HTTPError):
        llm(request).generate_json("s", "p", {})
    assert calls == ["primary"]


def test_all_models_overloaded_raises():
    request, _ = fake({"primary": [503], "backup": [429], "last": [503]})
    with pytest.raises(net.HTTPError):
        llm(request).generate_json("s", "p", {})


def test_thought_parts_are_ignored():
    from radar.llm import parse_gemini
    payload = {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": '{"a": 1}'}]}}]}
    assert parse_gemini(payload) == {"a": 1}