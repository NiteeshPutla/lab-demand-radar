"""Step 2: turn verified signals into a specific offering and an outreach hook."""

from . import catalog

SYSTEM = """You are a growth strategist for a company that builds training data and evaluations for AI labs. It sells:
{products}

It covers these domains: {domains}.

For each verified buying signal, propose the single most specific offering that would serve it.

Rules:
- offering is one sentence naming the exact artifact, not a category. Bad: "RL environments for SRE".
  Good: "Stateful Kubernetes incident-response environment where reward comes from verified service
  recovery, seeded with senior SRE decision traces."
- buyer is the team or role most likely to own the budget (e.g. "post-training / RL team").
- why_now ties the offering to the evidence in one sentence.
- opener is a 1-2 sentence outreach hook to that buyer. It may only reference facts in the evidence;
  never invent metrics, names or claims.
- confidence: high only when the evidence is first-party and names the task; low when it is indirect.
- disconfirming: one thing that, if true, would mean this is NOT a real opportunity."""

PROMPT = """Lab: {lab}

Verified signals:
{signals}"""


def schema():
    return {
        "type": "OBJECT",
        "properties": {
            "mappings": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "signal_id": {"type": "STRING"},
                        "product": {"type": "STRING", "enum": list(catalog.PRODUCTS)},
                        "offering": {"type": "STRING"},
                        "buyer": {"type": "STRING"},
                        "why_now": {"type": "STRING"},
                        "opener": {"type": "STRING"},
                        "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
                        "disconfirming": {"type": "STRING"},
                    },
                    "required": ["signal_id", "product", "offering", "buyer", "why_now",
                                 "opener", "confidence", "disconfirming"],
                },
            }
        },
        "required": ["mappings"],
    }


def system_prompt():
    products = "\n".join(f"- {k}: {v}" for k, v in catalog.PRODUCTS.items())
    return SYSTEM.format(products=products, domains=", ".join(catalog.DOMAINS))


def map_signals(lab, signals, llm):
    """Map a batch of signals for one lab. Returns {signal_id: mapping}; invalid rows are dropped."""
    lines = []
    for s in signals:
        lines.append(
            f"- id: {s['id']}\n  domain: {s['domain']}\n  source: {s['source_type']} ({s['url']})\n"
            f"  evidence: \"{s['evidence_quote']}\"\n  observation: {s['observation']}\n"
            f"  inferred need: {s['inferred_need']}"
        )
    result = llm.generate_json(system_prompt(), PROMPT.format(lab=lab, signals="\n".join(lines)), schema())
    known = {s["id"] for s in signals}
    out = {}
    for m in (result or {}).get("mappings", []):
        if not isinstance(m, dict):
            continue
        if m.get("signal_id") not in known or m.get("product") not in catalog.PRODUCTS:
            continue
        if m.get("confidence") not in ("high", "medium", "low"):
            continue
        if not all(str(m.get(k, "")).strip() for k in ("offering", "buyer", "why_now", "opener")):
            continue
        out[m["signal_id"]] = m
    return out
