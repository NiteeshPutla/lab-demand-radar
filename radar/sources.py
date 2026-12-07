"""Where evidence comes from: Tavily web search (per lab) and arXiv (field-wide)."""

from __future__ import annotations

import hashlib
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

from . import net
from .cache import DiskCache

MAX_DOC_CHARS = 15000


@dataclass
class Document:
    url: str
    title: str
    text: str
    published: str | None  # ISO date (YYYY-MM-DD) when known
    source: str  # "tavily" | "arxiv" | "jobs"
    query: str
    lab_hint: str | None = None
    first_party: bool = False  # published by the lab itself (its own job board)

    @property
    def id(self):
        return hashlib.sha1(self.url.encode()).hexdigest()[:12]

    def to_dict(self):
        return asdict(self)


class TavilySource:
    URL = "https://api.tavily.com/search"

    def __init__(self, api_key, *, time_range="month", max_results=5, cache=None):
        self.api_key = api_key
        self.time_range = time_range
        self.max_results = max_results
        self.cache = cache or DiskCache(None)

    def search(self, query, lab_hint=None):
        key = DiskCache.key("tavily", query, self.time_range, self.max_results)
        payload = self.cache.get(key)
        if payload is None:
            payload = net.request_json(
                "POST", self.URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json_body={
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": self.max_results,
                    "include_raw_content": True,
                    "time_range": self.time_range,
                },
            )
            self.cache.set(key, payload)
        return parse_tavily(payload, query, lab_hint)


def parse_tavily(payload, query, lab_hint=None):
    docs = []
    for item in payload.get("results", []):
        text = (item.get("raw_content") or item.get("content") or "").strip()
        if not item.get("url") or not text:
            continue
        docs.append(Document(
            url=item["url"],
            title=(item.get("title") or item["url"]).strip(),
            text=text[:MAX_DOC_CHARS],
            published=_iso_date(item.get("published_date")),
            source="tavily",
            query=query,
            lab_hint=lab_hint,
        ))
    return docs


class ArxivSource:
    URL = "https://export.arxiv.org/api/query"
    MIN_INTERVAL = 3.0  # arXiv API etiquette

    def __init__(self, *, max_results=8, cache=None, sleep=time.sleep):
        self.max_results = max_results
        self.cache = cache or DiskCache(None)
        self._sleep = sleep
        self._last = 0.0

    def search(self, query, lab_hint=None):
        key = DiskCache.key("arxiv", query, self.max_results)
        xml_text = self.cache.get(key)
        if xml_text is None:
            wait = self.MIN_INTERVAL - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            params = urllib.parse.urlencode({
                "search_query": query,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
                "max_results": self.max_results,
            })
            xml_text = net.request("GET", f"{self.URL}?{params}")
            self._last = time.monotonic()
            self.cache.set(key, xml_text)
        return parse_arxiv(xml_text, query)


class JobBoardSource:
    """Public job-board feeds (Greenhouse, Ashby): first-party, keyless, clean JSON."""

    URLS = {
        "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true",
        "ashby": "https://api.ashbyhq.com/posting-api/job-board/{slug}",
    }

    def __init__(self, *, cache=None):
        self.cache = cache or DiskCache(None)

    def fetch(self, lab, ats, slug):
        url = self.URLS[ats].format(slug=slug)
        key = DiskCache.key("jobs", url)
        payload = self.cache.get(key)
        if payload is None:
            payload = net.request_json("GET", url, timeout=90)
            self.cache.set(key, payload)
        parser = parse_greenhouse if ats == "greenhouse" else parse_ashby
        # Return every relevant role, best first: prefilter applies the per-lab cap only after
        # the domain check, so a strong role further down the board isn't cut before it is seen.
        return select_relevant_jobs(parser(payload, lab))


def parse_greenhouse(payload, lab):
    docs = []
    for job in payload.get("jobs", []):
        text = _html_to_text(job.get("content") or "")
        if not job.get("absolute_url") or not text:
            continue
        docs.append(Document(
            url=job["absolute_url"], title=f"{job.get('title', '').strip()} - {lab}",
            text=text[:MAX_DOC_CHARS],
            published=_iso_date(job.get("first_published") or job.get("updated_at")),
            source="jobs", query=f"{lab} job board", lab_hint=lab, first_party=True,
        ))
    return docs


def parse_ashby(payload, lab):
    docs = []
    for job in payload.get("jobs", []):
        if job.get("isListed") is False:
            continue
        text = (job.get("descriptionPlain") or _html_to_text(job.get("descriptionHtml") or "")).strip()
        url = job.get("jobUrl") or job.get("applyUrl")
        if not url or not text:
            continue
        docs.append(Document(
            url=url, title=f"{job.get('title', '').strip()} - {lab}", text=text[:MAX_DOC_CHARS],
            published=_iso_date(job.get("publishedAt")),
            source="jobs", query=f"{lab} job board", lab_hint=lab, first_party=True,
        ))
    return docs


def select_relevant_jobs(docs, limit=None):
    """Rank a lab's open roles by how clearly they are about training or evaluating models."""
    from .catalog import JOB_KEYWORDS
    from .extract import matched_terms, normalize, term_pattern

    pattern = term_pattern(JOB_KEYWORDS)

    def relevance(d):
        title, body = normalize(d.title), normalize(d.text)
        return 3 * len(matched_terms(pattern, title)) + len(matched_terms(pattern, body))

    scored = [(relevance(d), d) for d in docs]
    scored = [(s, d) for s, d in scored if s >= 3]  # one title hit, or several body hits
    scored.sort(key=lambda x: (x[0], x[1].published or ""), reverse=True)
    return [d for _, d in scored[:limit]]  # limit=None keeps all


def _html_to_text(value):
    import html
    import re
    text = html.unescape(html.unescape(value))  # Greenhouse double-encodes content
    text = re.sub(r"<(br|/p|/li|/h\d)[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


ATOM = "{http://www.w3.org/2005/Atom}"


def parse_arxiv(xml_text, query):
    root = ET.fromstring(xml_text)
    docs = []
    for entry in root.findall(f"{ATOM}entry"):
        url = (entry.findtext(f"{ATOM}id") or "").strip()
        title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
        summary = " ".join((entry.findtext(f"{ATOM}summary") or "").split())
        if not url or not summary:
            continue
        authors = [a.findtext(f"{ATOM}name") for a in entry.findall(f"{ATOM}author")]
        text = f"{title}\n\n{summary}\n\nAuthors: {', '.join(a for a in authors if a)}"
        docs.append(Document(
            url=url, title=title, text=text[:MAX_DOC_CHARS],
            published=_iso_date(entry.findtext(f"{ATOM}published")),
            source="arxiv", query=query, lab_hint=None,
        ))
    return docs


def _iso_date(value):
    if not value:
        return None
    value = str(value).strip()
    if len(value) >= 10 and value[4] == "-" and value[7] == "-":
        return value[:10]
    # Tavily sometimes returns RFC 2822 dates ("Mon, 01 Dec 2026 10:00:00 GMT").
    from email.utils import parsedate_to_datetime
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError):
        return None
