import pytest

from radar.llm import LLMError, parse_gemini
from radar.sources import parse_arxiv, parse_tavily

ARXIV = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2612.00001v1</id>
    <published>2026-12-01T18:00:00Z</published>
    <title>SREBench: Evaluating Agents on
      Live Incident Response</title>
    <summary>We introduce a benchmark of 400 incidents ...</summary>
    <author><name>A. Researcher</name></author>
  </entry>
  <entry><id></id><summary></summary></entry>
</feed>"""


def test_parse_arxiv():
    docs = parse_arxiv(ARXIV, "q")
    assert len(docs) == 1
    d = docs[0]
    assert d.title == "SREBench: Evaluating Agents on Live Incident Response"
    assert d.published == "2026-12-01"
    assert "A. Researcher" in d.text and d.source == "arxiv" and d.lab_hint is None


def test_parse_tavily_prefers_raw_content_and_skips_empty():
    payload = {"results": [
        {"url": "https://a.com", "title": "A", "content": "snippet", "raw_content": "full page",
         "published_date": "Tue, 01 Dec 2026 10:00:00 GMT"},
        {"url": "https://b.com", "title": "B", "content": "", "raw_content": None},
    ]}
    docs = parse_tavily(payload, "q", lab_hint="OpenAI")
    assert [d.url for d in docs] == ["https://a.com"]
    assert docs[0].text == "full page" and docs[0].published == "2026-12-01"
    assert docs[0].lab_hint == "OpenAI"


def test_parse_gemini():
    ok = {"candidates": [{"content": {"parts": [{"text": '{"signals": []}'}]}}]}
    assert parse_gemini(ok) == {"signals": []}
    with pytest.raises(LLMError):
        parse_gemini({"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(LLMError):
        parse_gemini({"candidates": [{"content": {"parts": [{"text": "not json"}]}}]})


from radar.sources import parse_ashby, parse_greenhouse, select_relevant_jobs  # noqa: E402

GREENHOUSE = {"jobs": [
    {"absolute_url": "https://job-boards.greenhouse.io/anthropic/jobs/1",
     "title": "Research Engineer, RL Environments", "first_published": "2026-11-28T10:00:00-05:00",
     "content": "&lt;p&gt;Build &lt;strong&gt;reinforcement learning&lt;/strong&gt; environments for agentic coding.&lt;/p&gt;"},
    {"absolute_url": "https://job-boards.greenhouse.io/anthropic/jobs/2", "title": "Office Manager",
     "first_published": "2026-11-29T10:00:00-05:00", "content": "&lt;p&gt;Run our office.&lt;/p&gt;"},
]}
ASHBY = {"jobs": [
    {"title": "Researcher, Post-Training Evals", "jobUrl": "https://jobs.ashbyhq.com/openai/1",
     "publishedAt": "2026-11-20T00:00:00Z", "isListed": True,
     "descriptionPlain": "Design evaluation suites and reward signals for agentic coding."},
    {"title": "Hidden role", "jobUrl": "https://jobs.ashbyhq.com/openai/2", "isListed": False,
     "descriptionPlain": "reinforcement learning eval benchmark"},
]}


def test_parse_greenhouse_decodes_html_and_marks_first_party():
    docs = parse_greenhouse(GREENHOUSE, "Anthropic")
    assert docs[0].text.startswith("Build reinforcement learning environments")
    assert "<" not in docs[0].text and docs[0].published == "2026-11-28"
    assert docs[0].first_party and docs[0].lab_hint == "Anthropic" and docs[0].source == "jobs"


def test_parse_ashby_skips_unlisted():
    docs = parse_ashby(ASHBY, "OpenAI")
    assert [d.title for d in docs] == ["Researcher, Post-Training Evals - OpenAI"]


def test_select_relevant_jobs_drops_unrelated_roles():
    docs = parse_greenhouse(GREENHOUSE, "Anthropic")
    assert [d.title for d in select_relevant_jobs(docs, 4)] == ["Research Engineer, RL Environments - Anthropic"]


def test_select_relevant_jobs_has_no_cap_by_default():
    jobs = [{"absolute_url": f"https://x/{i}", "title": f"RL Environments Engineer {i}",
             "first_published": "2026-11-01", "content": "reward design"} for i in range(6)]
    assert len(select_relevant_jobs(parse_greenhouse({"jobs": jobs}, "Anthropic"))) == 6
