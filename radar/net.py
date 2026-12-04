"""Tiny HTTP helper on the standard library: JSON in/out, retries with backoff."""

import json
import logging
import time
import urllib.error
import urllib.request

log = logging.getLogger(__name__)

RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class HTTPError(Exception):
    def __init__(self, status, body, url):
        super().__init__(f"HTTP {status} from {url}: {body[:300]}")
        self.status = status
        self.body = body


def request(method, url, *, headers=None, json_body=None, timeout=60, retries=3, backoff=2.0,
            sleep=time.sleep):
    data = None
    headers = dict(headers or {})
    headers.setdefault("User-Agent", "lab-demand-radar/1.0")
    if json_body is not None:
        data = json.dumps(json_body).encode()
        headers["Content-Type"] = "application/json"

    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in RETRY_STATUS and attempt < retries:
                wait = _retry_after(exc) or backoff * (2 ** attempt)
                log.warning("HTTP %s from %s, retrying in %.1fs", exc.code, _host(url), wait)
                sleep(wait)
                continue
            raise HTTPError(exc.code, body, _host(url)) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt < retries:
                wait = backoff * (2 ** attempt)
                log.warning("Network error from %s (%s), retrying in %.1fs", _host(url), exc, wait)
                sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


def request_json(method, url, **kwargs):
    return json.loads(request(method, url, **kwargs))


def _retry_after(exc):
    try:
        return float(exc.headers.get("Retry-After"))
    except (TypeError, ValueError):
        return None


def _host(url):
    # Never log query strings: some APIs take keys there.
    return url.split("?", 1)[0]
