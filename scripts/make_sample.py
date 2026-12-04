"""Write docs/data/sample.json: FICTIONAL labs and quotes, only to preview the dashboard layout.

The dashboard loads data/signals.json first and falls back to this file, showing a
"Sample data" banner. Never edit this into a real-looking scan.
"""

import json
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "data", "sample.json")


def sig(i, quote, title, stype, date, spec, says, infer, dis, conf="high", score=0.7):
    return {"id": f"s{i}", "url": "https://example.com/", "title": title, "published": date,
            "source_type": stype, "origin": "tavily", "evidence_quote": quote, "observation": says,
            "inferred_need": infer, "specificity": spec, "confidence": conf, "disconfirming": dis,
            "score": score}


sample = {
    "meta": {
        "generated_at": "2026-12-04T01:30:00+00:00", "model": "gemini-2.5-flash",
        "labs": ["Northwind AI", "Example Lab", "Contoso Research"], "time_range": "month",
        "dry_run": False, "sample": True, "error_count": 2, "errors": [], "rejected_examples": [],
        "counts": {"queries": 40, "documents": 131, "documents_after_filter": 52, "signals_extracted": 88,
                   "quotes_rejected": 9, "attributions_corrected": 3, "below_specificity": 31,
                   "signals_verified": 44, "signals_mapped": 41, "opportunities": 3},
    },
    "catalog": {},
    "opportunities": [
        {"id": "o1", "lab": "Northwind AI", "tier": "frontier", "domain": "site_reliability",
         "product": "rl_environment", "score": 82,
         "headline": "Stateful Kubernetes incident-response environment where reward comes from verified service recovery, seeded with senior SRE decision traces.",
         "buyer": "Post-training / RL environments team", "confidence": "high",
         "why_now": "They are hiring to build exactly this environment class and name recovery-based grading.",
         "opener": "Saw you're building multi-turn incident-response environments graded on service recovery. We have 1,000+ RL environments and senior-SRE decision traces; happy to share two that target that failure mode.",
         "signal_count": 2,
         "signals": [
             sig(1, "build environments for multi-turn tool use during live incident response, graded on whether the service actually recovers",
                 "Research Engineer, RL Environments (fictional)", "job_posting", "2026-11-28", 5,
                 "Job post for engineers building incident-response RL environments with recovery-based grading.",
                 "Suggests they lack enough realistic, verifiable SRE environments in-house.",
                 "The role is already filled and the environments are built internally."),
             sig(2, "our agents still struggle when the root cause spans more than one service",
                 "Engineering blog: lessons from agentic on-call (fictional)", "blog_post", "2026-11-12", 4,
                 "Blog says agents fail on root causes that span several services.",
                 "Suggests demand for expert traces of cross-service debugging.",
                 "The post describes a solved problem rather than an open one.", conf="medium", score=0.38),
         ]},
        {"id": "o2", "lab": "Example Lab", "tier": "emerging", "domain": "legal",
         "product": "evaluation", "score": 61,
         "headline": "Contract-review competence eval graded by senior counsel rubrics on clause-level risk calls.",
         "buyer": "Applied research / evals lead", "confidence": "medium",
         "why_now": "Their release notes call out legal review as a target vertical without a published eval.",
         "opener": "Your latest release names contract review as a focus. We build professional-competence evals graded by senior counsel; would a clause-risk eval be useful before your next release?",
         "signal_count": 1,
         "signals": [sig(3, "we are expanding into contract review for enterprise legal teams",
                         "Release notes (fictional)", "model_release", "2026-11-20", 3,
                         "Release notes name contract review as an expansion area.",
                         "Suggests they need a way to measure legal-review quality.",
                         "They already license a legal benchmark.", conf="medium", score=0.61)]},
        {"id": "o3", "lab": "Contoso Research", "tier": "enterprise", "domain": "cybersecurity",
         "product": "expert_decision_data", "score": 47,
         "headline": "Decision traces of senior analysts triaging vulnerability reports: what they checked, what they dismissed, and why.",
         "buyer": "Security AI product team", "confidence": "low",
         "why_now": "A new paper from the team benchmarks triage but reports a gap against human experts.",
         "opener": "Your triage paper reports a gap to expert analysts. We capture how senior analysts make those calls, including the options they reject; would traces like that help close it?",
         "signal_count": 1,
         "signals": [sig(4, "a substantial gap remains between the agent and experienced security analysts",
                         "Paper: agentic vulnerability triage (fictional)", "research_paper", "2026-10-30", 4,
                         "Paper reports agents trail experienced analysts at triage.",
                         "Suggests expert judgment data is the missing ingredient.",
                         "The gap is due to tooling, not judgment.", conf="low", score=0.47)]},
    ],
}

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(sample, fh, indent=2)
    print("wrote", os.path.normpath(OUT))
