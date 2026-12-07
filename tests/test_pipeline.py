import json
import re
from datetime import datetime, timezone

from radar import pipeline
from radar.sources import Document

NOW = datetime(2026, 12, 4, tzinfo=timezone.utc)

JOB = Document(
    url="https://example.com/anthropic-job", title="Research Engineer, RL Environments - Anthropic",
    text=("Anthropic is hiring a Research Engineer to build reinforcement learning environments for "
          "multi-turn tool use in Kubernetes incident response, graded on verified service recovery."),
    published="2026-11-28", source="tavily", query="q", lab_hint="Anthropic",
)
BLOG = Document(
    url="https://example.com/openai-blog", title="OpenAI: evaluating agents on security work",
    text=("OpenAI released a new cybersecurity evaluation measuring whether agents can triage "
          "vulnerability reports the way senior security engineers do."),
    published="2026-11-10", source="tavily", query="q", lab_hint="OpenAI",
)
OFF_TOPIC = Document(  # search drifted: page never mentions the lab
    url="https://example.com/other", title="Generic benchmark news",
    text="A startup released a coding agent benchmark for software engineering.",
    published="2026-11-30", source="tavily", query="q", lab_hint="OpenAI",
)
NO_DEMAND = Document(
    url="https://example.com/anthropic-office", title="Anthropic opens office",
    text="Anthropic opened a new office in Bengaluru.", published="2026-11-30",
    source="tavily", query="q", lab_hint="Anthropic",
)


class FakeWeb:
    def search(self, query, lab_hint=None):
        if "system card" in query and lab_hint == "OpenAI":
            raise RuntimeError("HTTP 500")
        return {"Anthropic": [JOB, NO_DEMAND], "OpenAI": [BLOG, OFF_TOPIC, BLOG]}.get(lab_hint, [])


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.prompts = []

    def generate_json(self, system, prompt, schema):
        self.prompts.append(prompt)
        if "Verified signals" in prompt:
            ids = re.findall(r"- id: (\w+)", prompt)
            return {"mappings": [
                {"signal_id": i, "product": "rl_environment", "offering": f"Offering for {i}",
                 "buyer": "post-training team", "why_now": "because", "opener": "hello",
                 "confidence": "high", "disconfirming": "already built in-house"} for i in ids
            ] + [{"signal_id": "ghost", "product": "rl_environment", "offering": "x", "buyer": "x",
                  "why_now": "x", "opener": "x", "confidence": "high", "disconfirming": "x"}]}
        if JOB.url in prompt:
            return {"signals": [
                {"lab": "Anthropic", "source_type": "job_posting", "domain": "site_reliability",
                 "evidence_quote": "multi-turn tool use in Kubernetes incident response, graded on verified service recovery",
                 "observation": "o", "inferred_need": "Suggests ...", "specificity": 5},
                {"lab": "Anthropic", "source_type": "job_posting", "domain": "cybersecurity",
                 "evidence_quote": "build red-team environments for exploit development at scale",  # invented
                 "observation": "o", "inferred_need": "i", "specificity": 5},
            ]}
        if BLOG.url in prompt:
            return {"signals": [
                {"lab": "Meta", "source_type": "eval_release", "domain": "cybersecurity",  # wrong lab
                 "evidence_quote": "triage vulnerability reports the way senior security engineers do",
                 "observation": "o", "inferred_need": "i", "specificity": 4},
                {"lab": "OpenAI", "source_type": "eval_release", "domain": "cybersecurity",
                 "evidence_quote": "OpenAI released a new cybersecurity evaluation",
                 "observation": "o", "inferred_need": "i", "specificity": 2},  # too vague
            ]}
        raise AssertionError("unexpected prompt")


def run(**kw):
    config = pipeline.Config(labs=["Anthropic", "OpenAI"], use_arxiv=False, model="fake")
    return pipeline.run(config, web=FakeWeb(), llm=kw.get("llm", FakeLLM()), now=NOW)


def test_end_to_end_guards_and_ranking():
    result = run()
    c = result["meta"]["counts"]
    assert c["queries"] == 6
    assert result["meta"]["error_count"] == 1                # failed query isolated
    assert c["documents"] == 4                               # duplicate BLOG removed
    assert c["documents_after_filter"] == 2                  # off-topic + no-demand pages dropped
    assert c["signals_extracted"] == 4
    assert c["quotes_rejected"] == 1                         # invented quote caught
    assert c["attributions_corrected"] == 1                  # "Meta" not in source
    assert c["below_specificity"] == 1
    assert c["signals_verified"] == 2 and c["signals_mapped"] == 2

    opps = result["opportunities"]
    assert [o["lab"] for o in opps] == ["Anthropic", "Unattributed"]
    top = opps[0]
    assert top["domain"] == "site_reliability" and top["product"] == "rl_environment"
    assert 0 < top["score"] <= 100 and top["signals"][0]["url"] == JOB.url
    assert result["meta"]["rejected_examples"][0]["quote"].startswith("build red-team")


def test_failed_extraction_is_isolated():
    class Flaky(FakeLLM):
        def generate_json(self, system, prompt, schema):
            if BLOG.url in prompt and "Verified signals" not in prompt:
                raise RuntimeError("timeout")
            return super().generate_json(system, prompt, schema)

    result = run(llm=Flaky())
    assert result["meta"]["counts"]["opportunities"] == 1
    assert any(e["stage"] == "extract" for e in result["meta"]["errors"])


def test_dry_run_makes_no_llm_calls():
    config = pipeline.Config(labs=["Anthropic"], use_arxiv=False)
    result = pipeline.run(config, web=FakeWeb(), llm=None, now=NOW, dry_run=True)
    assert [d["url"] for d in result["documents"]] == [JOB.url]


def test_empty_run_never_overwrites_good_output(tmp_path):
    out = tmp_path / "signals.json"
    good = run()
    assert pipeline.write_output(str(out), good)
    assert not pipeline.write_output(str(out), {"meta": {}, "opportunities": []})
    assert json.loads(out.read_text())["opportunities"]
    assert pipeline.write_output(str(out), {"meta": {}, "opportunities": []}, allow_empty=True)


def test_job_board_post_is_first_party_and_attribution_is_forced():
    job = Document(
        url="https://jobs.example.com/1", title="Research Engineer, Evals - Cohere",
        text="You will build an evaluation benchmark for agentic coding agents on real repositories.",
        published="2026-12-01", source="jobs", query="q", lab_hint="Cohere", first_party=True,
    )

    class Jobs:
        def fetch(self, lab, ats, slug):
            assert (lab, ats, slug) == ("Cohere", "ashby", "cohere")
            return [job]

    class LLM(FakeLLM):
        def generate_json(self, system, prompt, schema):
            if job.url in prompt and "Verified signals" not in prompt:
                return {"signals": [{"lab": "Unattributed", "source_type": "blog_post",
                                     "domain": "software_engineering",
                                     "evidence_quote": "build an evaluation benchmark for agentic coding agents",
                                     "observation": "o", "inferred_need": "i", "specificity": 4}]}
            return super().generate_json(system, prompt, schema)

    config = pipeline.Config(labs=["Cohere"], use_arxiv=False)
    result = pipeline.run(config, jobs=Jobs(), llm=LLM(), now=NOW, run_url="https://github.com/x/y/actions/runs/1")
    opp = result["opportunities"][0]
    assert opp["lab"] == "Cohere" and opp["signals"][0]["source_type"] == "job_posting"
    assert result["meta"]["counts"]["attributions_corrected"] == 1
    assert result["meta"]["run_url"].endswith("/runs/1")


def test_job_cap_applies_after_domain_filter():
    """Generic post-training roles that rank higher must not crowd out a domain-specific role."""
    from radar.sources import JobBoardSource

    def job(i, title, content):
        return {"absolute_url": f"https://jobs.example.com/{i}", "title": title,
                "first_published": "2026-12-01", "content": content}

    board = {"jobs": [job(i, f"Post-Training Researcher {i}", "Post-training and evaluation of frontier models.")
                      for i in range(4)]
             + [job("sre", "RL Environments Engineer", "Build RL environments for Kubernetes incident response.")]}

    class Cache:  # serve the board from "cache" so no network call is made
        def get(self, key):
            return board

        def set(self, key, value):
            pass

    docs = JobBoardSource(cache=Cache()).fetch("Cohere", "greenhouse", "cohere")
    config = pipeline.Config(labs=["Cohere"], use_arxiv=False, max_jobs_per_lab=4)
    kept = pipeline.prefilter(docs, config, pipeline.Report())
    assert [d.url for d in kept] == ["https://jobs.example.com/sre"]
