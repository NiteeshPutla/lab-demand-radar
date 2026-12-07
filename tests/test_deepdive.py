from radar import pipeline
from radar.deepdive import DeepDiveAgent, _arxiv_query
from radar.sources import Document

OPP = {
    "lab": "Anthropic", "domain": "site_reliability", "product": "rl_environment",
    "headline": "Stateful Kubernetes incident-response environment", "score": 90,
    "signals": [{"url": "https://known.example/job", "evidence_quote": "existing quote"}],
}
BOARD_JOB = Document(
    url="https://job-boards.greenhouse.io/anthropic/jobs/9", title="RL Environments Engineer - Anthropic",
    text="You will build reinforcement learning environments for on-call incident response on Kubernetes clusters.",
    published="2026-12-01", source="jobs", query="q", lab_hint="Anthropic", first_party=True,
)
OTHER_LAB_PAGE = Document(
    url="https://blog.example/other", title="A startup's SRE benchmark",
    text="We release an incident response benchmark for agents running Kubernetes.",
    published="2026-11-20", source="tavily", query="q", lab_hint="Anthropic",
)
KNOWN_PAGE = Document(
    url="https://known.example/job", title="Anthropic job", text="Anthropic builds incident response environments.",
    published=None, source="tavily", query="q", lab_hint="Anthropic",
)


class Jobs:
    def fetch(self, lab, ats, slug):
        return [BOARD_JOB]


class Web:
    def search(self, query, lab_hint=None):
        return [OTHER_LAB_PAGE, KNOWN_PAGE]


class Script:
    """LLM stub that plays back a fixed list of actions and records the prompts it saw."""

    def __init__(self, actions):
        self.actions, self.prompts = list(actions), []

    def generate_json(self, system, prompt, schema):
        self.prompts.append(prompt)
        return self.actions.pop(0) if self.actions else {"reasoning": "out of script", "tool": "finish",
                                                        "verdict": "inconclusive", "summary": "done"}


def agent(actions, **kw):
    llm = Script(actions)
    return DeepDiveAgent(llm, web=Web(), jobs=Jobs(), **kw), llm


QUOTE = "build reinforcement learning environments for on-call incident response on Kubernetes clusters"


def test_agent_searches_reads_retries_after_rejection_and_corroborates():
    a, llm = agent([
        {"reasoning": "first-hand source first", "tool": "search_job_board", "query": "incident response kubernetes"},
        {"reasoning": "quote without reading", "tool": "record_evidence", "doc_id": "d1",
         "quote": "build RL environments for SRE teams at scale and across all clouds", "stance": "supports"},
        {"reasoning": "read it", "tool": "read", "doc_id": "d1", "focus": "incident"},
        {"reasoning": "exact text", "tool": "record_evidence", "doc_id": "d1", "quote": QUOTE,
         "stance": "supports", "note": "first-party role"},
        {"reasoning": "enough", "tool": "finish", "verdict": "corroborated", "summary": "Open role confirms it."},
    ])
    r = a.investigate(OPP)
    assert r["verdict"] == "corroborated" and r["finished"] and not r["verdict_adjusted"]
    assert r["quotes_rejected"] == 1 and len(r["evidence"]) == 1
    assert r["evidence"][0]["source_type"] == "job_posting"
    assert [s["tool"] for s in r["steps"]] == ["search_job_board", "record_evidence", "read",
                                              "record_evidence", "finish"]
    # The rejection was fed back to the model before it decided to read.
    assert "REJECTED: quote not found" in llm.prompts[2]


def test_unsupported_verdict_is_downgraded():
    a, _ = agent([{"reasoning": "confident", "tool": "finish", "verdict": "corroborated", "summary": "trust me"}])
    r = a.investigate(OPP)
    assert r["verdict"] == "inconclusive" and r["claimed_verdict"] == "corroborated" and r["verdict_adjusted"]


def test_known_and_unrelated_pages_cannot_be_evidence():
    a, _ = agent([
        {"reasoning": "", "tool": "search_web", "query": "anthropic incident response"},
        {"reasoning": "", "tool": "record_evidence", "doc_id": "d1", "stance": "supports",
         "quote": "We release an incident response benchmark for agents running Kubernetes."},
        {"reasoning": "", "tool": "record_evidence", "doc_id": "d2", "stance": "supports",
         "quote": "Anthropic builds incident response environments."},
    ])
    r = a.investigate(OPP)
    obs = [s["observation"] for s in r["steps"]]
    assert "never names Anthropic" in obs[1]
    assert "already part of the opportunity" in obs[2]
    assert r["evidence"] == [] and r["verdict"] == "inconclusive"


def test_budgets_and_bad_actions():
    a, _ = agent([{"reasoning": "", "tool": "search_web", "query": f"q{i}"} for i in range(3)]
                 + [{"reasoning": "", "tool": "teleport"}, {"reasoning": "", "tool": "read", "doc_id": "d99"}],
                 max_steps=5, max_searches=2)
    r = a.investigate(OPP)
    obs = [s["observation"] for s in r["steps"]]
    assert r["searches"] == 2 and "budget exhausted" in obs[2]
    assert "unknown tool" in obs[3] and "unknown doc_id" in obs[4]
    assert not r["finished"] and "step budget" in r["summary"]


def test_lab_without_job_board_is_told_to_use_web():
    a, _ = agent([{"reasoning": "", "tool": "search_job_board", "query": "rl"}])
    r = a.investigate({**OPP, "lab": "Mistral AI"})
    assert "no public job-board feed" in r["steps"][0]["observation"]


def test_failing_tool_becomes_an_observation():
    class Broken:
        def search(self, query, lab_hint=None):
            raise RuntimeError("HTTP 500")

    a = DeepDiveAgent(Script([{"reasoning": "", "tool": "search_web", "query": "x"}]), web=Broken(), max_steps=1)
    assert "search_web failed" in a.investigate(OPP)["steps"][0]["observation"]


def test_arxiv_query_builder():
    assert _arxiv_query("RL environments for SRE") == "all:environments AND all:for AND all:SRE"
    assert _arxiv_query('abs:"incident"') == 'abs:"incident"'


def test_pipeline_runs_agent_on_top_n_and_isolates_failures():
    class Agent:
        def __init__(self):
            self.seen = []

        def investigate(self, opp):
            self.seen.append(opp["id"])
            if len(self.seen) == 2:
                raise RuntimeError("all models overloaded")
            return {"verdict": "corroborated", "steps": [{}, {}], "evidence": [{}], "searches": 1,
                    "quotes_rejected": 0}

    opps = [{"id": f"o{i}", "lab": "Anthropic", "domain": "sre"} for i in range(4)]
    report = pipeline.Report()
    ag = Agent()
    pipeline.deep_dive(opps, ag, pipeline.Config(deep_dive_top=3), report)
    assert ag.seen == ["o0", "o1", "o2"]
    assert "deep_dive" in opps[0] and "deep_dive" not in opps[1] and "deep_dive" not in opps[3]
    assert report.counts["deep_dives"] == 2 and report.counts["agent_corroborated"] == 2
    assert report.errors[0]["stage"] == "deep_dive"
