"""End-to-end run: collect -> filter -> extract -> verify -> map -> score -> rank -> deep dive.

The first six stages are a fixed pipeline. The last one is an agent (see deepdive.py) that
investigates the top opportunities and chooses its own follow-up searches.

Every stage isolates failures per item (one bad page or one failed LLM call never
kills the run) and records them in the run report shipped with the output.
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import catalog, extract, mapping, scoring

log = logging.getLogger(__name__)


@dataclass
class Config:
    labs: list = field(default_factory=catalog.lab_names)
    use_arxiv: bool = True
    max_docs_per_lab: int = 6     # web-search pages per lab
    max_jobs_per_lab: int = 4     # first-party job posts per lab (kept separately)
    max_arxiv_docs: int = 10
    min_specificity: int = 3
    map_batch_size: int = 8
    max_opportunities: int = 25
    time_range: str = "month"
    model: str = ""
    deep_dive_top: int = 5        # how many top opportunities the agent investigates (0 = off)


def run(config, *, web=None, arxiv=None, jobs=None, llm=None, now=None, dry_run=False, run_url=None,
        agent=None):
    now = now or datetime.now(timezone.utc)
    report = Report()
    report.run_url = run_url

    docs = collect(config, web, arxiv, report, jobs=jobs)
    docs = prefilter(docs, config, report)
    if dry_run:
        return {"meta": report.meta(config, now, dry_run=True), "documents": [d.to_dict() for d in docs]}

    signals = extract_and_verify(docs, llm, config, report)
    mapped = map_all(signals, llm, config, report)
    opportunities = rank(mapped, config, now, report)
    deep_dive(opportunities, agent, config, report)
    return {
        "meta": report.meta(config, now),
        "catalog": {"products": catalog.PRODUCTS, "domains": list(catalog.DOMAINS)},
        "opportunities": opportunities,
    }


# --- stages -----------------------------------------------------------------

def collect(config, web, arxiv, report, jobs=None):
    docs = []
    for lab in config.labs:
        board = (catalog.lab_by_name(lab) or {}).get("jobs")
        if jobs is not None and board:
            report.counts["queries"] += 1
            try:
                docs.extend(jobs.fetch(lab, board["ats"], board["slug"]))
            except Exception as exc:  # noqa: BLE001
                report.error("jobs", f"{lab} ({board['ats']})", exc)
    for lab in config.labs:
        if web is None:
            break
        for template in catalog.LAB_QUERY_TEMPLATES:
            query = template.format(lab=lab)
            report.counts["queries"] += 1
            try:
                docs.extend(web.search(query, lab_hint=lab))
            except Exception as exc:  # noqa: BLE001 - isolate every query
                report.error("search", query, exc)
    if config.use_arxiv and arxiv is not None:
        for query in catalog.ARXIV_QUERIES:
            report.counts["queries"] += 1
            try:
                docs.extend(arxiv.search(query))
            except Exception as exc:  # noqa: BLE001
                report.error("arxiv", query, exc)

    seen, unique = set(), []
    for d in docs:
        if d.url not in seen:
            seen.add(d.url)
            unique.append(d)
    report.counts["documents"] = len(unique)
    return unique


def prefilter(docs, config, report):
    """Cheap keyword gate before any LLM spend."""
    demand = extract.term_pattern(catalog.DEMAND_KEYWORDS)
    domain = extract.term_pattern([w for words in catalog.DOMAINS.values() for w in words])
    kept_by_lab, arxiv_docs, jobs_by_lab = {}, [], {}
    for d in docs:
        text = extract.normalize(d.title + " " + d.text)
        if not demand.search(text) or not domain.search(text):
            continue
        if d.first_party:
            jobs_by_lab.setdefault(d.lab_hint, []).append(d)  # the lab's own board: no mention check
        elif d.lab_hint:
            if not extract.lab_mentioned(d.lab_hint, d.title + " " + d.text):
                continue  # search drifted to a page about someone else
            kept_by_lab.setdefault(d.lab_hint, []).append(d)
        else:
            arxiv_docs.append(d)

    def newest_first(items):
        return sorted(items, key=lambda d: d.published or "0000", reverse=True)

    kept = []
    for items in jobs_by_lab.values():
        kept.extend(items[: config.max_jobs_per_lab])  # already ranked by relevance at the source
    for items in kept_by_lab.values():
        kept.extend(newest_first(items)[: config.max_docs_per_lab])
    kept.extend(newest_first(arxiv_docs)[: config.max_arxiv_docs])
    report.counts["documents_after_filter"] = len(kept)
    return kept


def extract_and_verify(docs, llm, config, report):
    verified, seen_quotes = [], set()
    for doc in docs:
        try:
            raw = extract.extract_signals(doc, llm)
        except Exception as exc:  # noqa: BLE001
            report.error("extract", doc.url, exc)
            continue
        for s in raw:
            report.counts["signals_extracted"] += 1
            quote = str(s.get("evidence_quote", "")).strip()
            if not extract.verify_quote(quote, doc.title + "\n" + doc.text):
                report.counts["quotes_rejected"] += 1
                report.reject(s.get("lab"), quote, doc.url)
                continue
            lab = s.get("lab") or catalog.UNATTRIBUTED
            if doc.first_party:
                # The lab's own job board: attribution and source type are facts, not model guesses.
                if lab != doc.lab_hint:
                    report.counts["attributions_corrected"] += 1
                lab = doc.lab_hint
                s["source_type"] = "job_posting"
            elif lab != catalog.UNATTRIBUTED and not extract.lab_mentioned(lab, doc.title + " " + doc.text):
                report.counts["attributions_corrected"] += 1
                lab = catalog.UNATTRIBUTED
            try:
                specificity = int(s.get("specificity") or 0)
            except (TypeError, ValueError):
                specificity = 0
            if specificity < config.min_specificity:
                report.counts["below_specificity"] += 1
                continue
            key = extract.normalize(quote)
            if key in seen_quotes:
                continue
            seen_quotes.add(key)
            verified.append({
                "id": hashlib.sha1((doc.url + key).encode()).hexdigest()[:10],
                "lab": lab,
                "domain": s.get("domain") if s.get("domain") in catalog.DOMAINS else "software_engineering",
                "source_type": s.get("source_type") if s.get("source_type") in catalog.SOURCE_TYPES else "other",
                "evidence_quote": quote,
                "observation": str(s.get("observation", "")).strip(),
                "inferred_need": str(s.get("inferred_need", "")).strip(),
                "specificity": specificity,
                "url": doc.url,
                "title": doc.title,
                "published": doc.published,
                "origin": doc.source,
            })
    report.counts["signals_verified"] = len(verified)
    return verified


def map_all(signals, llm, config, report):
    by_lab = {}
    for s in signals:
        by_lab.setdefault(s["lab"], []).append(s)
    mapped = []
    for lab, items in by_lab.items():
        for i in range(0, len(items), config.map_batch_size):
            batch = items[i: i + config.map_batch_size]
            try:
                result = mapping.map_signals(lab, batch, llm)
            except Exception as exc:  # noqa: BLE001
                report.error("map", lab, exc)
                continue
            for s in batch:
                m = result.get(s["id"])
                if m:
                    mapped.append({**s, **{k: v for k, v in m.items() if k != "signal_id"}})
    report.counts["signals_mapped"] = len(mapped)
    return mapped


def rank(mapped, config, now, report):
    today = now.date()
    groups = {}
    for s in mapped:
        lab = catalog.lab_by_name(s["lab"])
        tier = lab["tier"] if lab else None
        s["score"] = round(scoring.signal_score(s, tier, today), 4)
        groups.setdefault((s["lab"], s["domain"], s["product"]), {"tier": tier, "signals": []})["signals"].append(s)

    opportunities = []
    for (lab, domain, product), g in groups.items():
        sigs = sorted(g["signals"], key=lambda s: s["score"], reverse=True)
        top = sigs[0]
        opportunities.append({
            "id": hashlib.sha1(f"{lab}|{domain}|{product}".encode()).hexdigest()[:10],
            "lab": lab,
            "tier": g["tier"],
            "domain": domain,
            "product": product,
            "score": round(100 * scoring.opportunity_score(s["score"] for s in sigs)),
            "headline": top["offering"],
            "buyer": top["buyer"],
            "why_now": top["why_now"],
            "opener": top["opener"],
            "confidence": top["confidence"],
            "signal_count": len(sigs),
            "signals": [{k: s[k] for k in (
                "id", "url", "title", "published", "source_type", "origin", "evidence_quote",
                "observation", "inferred_need", "specificity", "confidence", "disconfirming", "score",
            )} for s in sigs],
        })
    opportunities.sort(key=lambda o: (o["score"], o["signal_count"]), reverse=True)
    opportunities = opportunities[: config.max_opportunities]
    report.counts["opportunities"] = len(opportunities)
    return opportunities


def deep_dive(opportunities, agent, config, report):
    """Let the agent investigate the top opportunities. Ranking is not changed: the verdict is
    shown next to the score so a person can weigh it (the agent has no eval set yet)."""
    if agent is None or config.deep_dive_top <= 0:
        return
    for opp in opportunities[: config.deep_dive_top]:
        try:
            result = agent.investigate(opp)
        except Exception as exc:  # noqa: BLE001
            report.error("deep_dive", f"{opp['lab']} / {opp['domain']}", exc)
            continue
        opp["deep_dive"] = result
        c = report.counts
        c["deep_dives"] += 1
        c["agent_steps"] += len(result["steps"])
        c["agent_searches"] += result["searches"]
        c["agent_evidence_verified"] += len(result["evidence"])
        c["agent_quotes_rejected"] += result["quotes_rejected"]
        c["agent_" + result["verdict"]] += 1


# --- output -----------------------------------------------------------------

def write_output(path, result, *, allow_empty=False):
    """Atomic write. Refuses to replace a good file with an empty run unless told to."""
    if not result.get("opportunities") and os.path.exists(path) and not allow_empty:
        log.warning("Run produced no opportunities; keeping the previous %s", path)
        return False
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return True


class Report:
    COUNT_KEYS = (
        "queries", "documents", "documents_after_filter", "signals_extracted", "quotes_rejected",
        "attributions_corrected", "below_specificity", "signals_verified", "signals_mapped",
        "opportunities", "deep_dives", "agent_steps", "agent_searches", "agent_evidence_verified",
        "agent_quotes_rejected", "agent_corroborated", "agent_weakened", "agent_inconclusive",
    )

    def __init__(self):
        self.counts = {k: 0 for k in self.COUNT_KEYS}
        self.errors = []
        self.rejected = []
        self.run_url = None

    def error(self, stage, item, exc):
        log.warning("%s failed for %s: %s", stage, item, exc)
        self.errors.append({"stage": stage, "item": str(item)[:200], "error": str(exc)[:300]})

    def reject(self, lab, quote, url):
        if len(self.rejected) < 5:
            self.rejected.append({"lab": lab, "quote": quote[:300], "url": url})

    def meta(self, config, now, dry_run=False):
        return {
            "generated_at": now.isoformat(timespec="seconds"),
            "run_url": self.run_url,
            "model": config.model,
            "labs": config.labs,
            "time_range": config.time_range,
            "dry_run": dry_run,
            "sample": False,
            "counts": self.counts,
            "errors": self.errors[:20],
            "error_count": len(self.errors),
            "rejected_examples": self.rejected,
        }
