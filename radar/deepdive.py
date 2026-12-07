"""Step 5 (agentic): a deep-dive agent that tries to corroborate or refute the top opportunities.

The pipeline before this step is fixed: every page goes through the same stages. This step is
an agent: for one opportunity, the model decides which tool to call next (the lab's job board,
web search, arXiv, reading a page), when it has enough, and what its verdict is.

The model chooses what to do; the code still decides what counts as evidence:
  * every quote the agent records goes through the same verbatim quote guard as the pipeline,
    and the rejection is returned to the agent so it can read the page and try again;
  * a page that never names the lab can't be evidence about that lab (unless it is the
    lab's own job board);
  * evidence already behind the opportunity doesn't count - it has to be independent;
  * a "corroborated" or "weakened" verdict needs at least one verified quote with that stance,
    otherwise the code downgrades it to "inconclusive";
  * hard budgets on steps and searches.
"""

import logging
import re

from . import catalog, extract

log = logging.getLogger(__name__)

TOOLS = ["search_job_board", "search_web", "search_arxiv", "read", "record_evidence", "finish"]
VERDICTS = ["corroborated", "weakened", "inconclusive"]
STANCES = ["supports", "contradicts"]

SYSTEM = """You are a research agent working for a company that sells AI labs:
{products}

You are given one sales opportunity that a pipeline found. Your job is to check it: find independent,
first-hand evidence that the lab really needs this offering (stance "supports"), or evidence that it
does not, e.g. it already built or bought it, or moved away from it (stance "contradicts").

Tools (one per turn):
- search_job_board(query): the lab's own open roles matching keywords. Best first-hand evidence.
- search_web(query): web search, recent results. Good for lab blogs, papers, system cards, interviews.
- search_arxiv(query): recent arXiv papers matching keywords.
- read(doc_id, focus): read a result in full, optionally jumping to a phrase. Read before you quote.
- record_evidence(doc_id, quote, stance, note): record a quote copied EXACTLY from a document you
  have read (40-300 characters). The system checks it word for word and tells you if it is rejected.
- finish(verdict, summary): verdict is corroborated, weakened or inconclusive; summary is 1-2
  sentences a salesperson can act on.

Rules:
- Prefer the lab's own sources. Evidence already listed under the opportunity does not count.
- Never invent quotes. If a quote is rejected, read the document and copy the exact text.
- Stop as soon as you have one or two strong independent pieces of evidence, or the budget is low.
- Keep reasoning to one short sentence."""

PROMPT = """OPPORTUNITY
Lab: {lab}
Domain: {domain}
Offering: {product} - {headline}
Existing evidence (does not count again):
{existing}

BUDGET: {steps_left} steps left, {searches_left} searches left.

HISTORY
{history}

Choose your next action."""


def schema():
    s = lambda **kw: {"type": "STRING", **kw}  # noqa: E731
    return {
        "type": "OBJECT",
        "properties": {
            "reasoning": s(),
            "tool": s(enum=TOOLS),
            "query": s(),
            "doc_id": s(),
            "focus": s(),
            "quote": s(),
            "stance": s(enum=STANCES),
            "note": s(),
            "verdict": s(enum=VERDICTS),
            "summary": s(),
        },
        "required": ["reasoning", "tool"],
    }


class DeepDiveAgent:
    def __init__(self, llm, *, web=None, arxiv=None, jobs=None, max_steps=8, max_searches=4,
                 results_per_search=5, read_chars=3000):
        self.llm = llm
        self.web, self.arxiv, self.jobs = web, arxiv, jobs
        self.max_steps = max_steps
        self.max_searches = max_searches
        self.results_per_search = results_per_search
        self.read_chars = read_chars

    def investigate(self, opp):
        run = _Investigation(self, opp)
        return run.go()


class _Investigation:
    def __init__(self, agent, opp):
        self.a = agent
        self.opp = opp
        self.lab = opp["lab"]
        self.docs = {}  # doc_id -> Document
        self.seen_urls = {}  # url -> doc_id, so repeated results keep their id
        self.known_urls = {s["url"] for s in opp.get("signals", [])}
        self.steps, self.evidence, self.rejected = [], [], 0
        self.searches = 0
        self.history = []

    # -- loop ------------------------------------------------------------------

    def go(self):
        verdict, summary, finished = None, "", False
        for n in range(1, self.a.max_steps + 1):
            action = self.a.llm.generate_json(SYSTEM.format(products=_products()), self._prompt(n), schema())
            action = action if isinstance(action, dict) else {}
            tool = action.get("tool")
            if tool == "finish":
                verdict, summary = action.get("verdict"), str(action.get("summary", "")).strip()
                self._log(n, action, "finished")
                finished = True
                break
            observation = self._dispatch(tool, action)
            self._log(n, action, observation)

        claimed = verdict
        verdict = self._grounded_verdict(verdict)
        if not finished:
            summary = summary or "Stopped at the step budget before reaching a conclusion."
        return {
            "verdict": verdict,
            "claimed_verdict": claimed,
            "verdict_adjusted": claimed is not None and claimed != verdict,
            "summary": summary,
            "finished": finished,
            "steps": self.steps,
            "evidence": self.evidence,
            "searches": self.searches,
            "quotes_rejected": self.rejected,
        }

    def _grounded_verdict(self, claimed):
        supports = any(e["stance"] == "supports" for e in self.evidence)
        contradicts = any(e["stance"] == "contradicts" for e in self.evidence)
        if claimed == "corroborated" and supports:
            return "corroborated"
        if claimed == "weakened" and contradicts:
            return "weakened"
        return "inconclusive"

    # -- tools -----------------------------------------------------------------

    def _dispatch(self, tool, action):
        try:
            if tool in ("search_job_board", "search_web", "search_arxiv"):
                return self._search(tool, str(action.get("query", "")).strip())
            if tool == "read":
                return self._read(action.get("doc_id"), action.get("focus"))
            if tool == "record_evidence":
                return self._record(action)
            return f"error: unknown tool {tool!r}. Use one of {', '.join(TOOLS)}."
        except Exception as exc:  # noqa: BLE001 - a failed tool is an observation, not a crash
            log.warning("deep-dive tool %s failed: %s", tool, exc)
            return f"error: {tool} failed ({str(exc)[:120]}). Try a different action."

    def _search(self, tool, query):
        if not query:
            return "error: query is required."
        if self.searches >= self.a.max_searches:
            return "search budget exhausted: read, record_evidence or finish."
        self.searches += 1

        if tool == "search_job_board":
            board = (catalog.lab_by_name(self.lab) or {}).get("jobs")
            if not board or self.a.jobs is None:
                return f"{self.lab} has no public job-board feed. Use search_web instead."
            docs = _rank_by_query(self.a.jobs.fetch(self.lab, board["ats"], board["slug"]), query)
        elif tool == "search_web":
            if self.a.web is None:
                return "web search is not available."
            docs = self.a.web.search(query, lab_hint=self.lab)
        else:
            if self.a.arxiv is None:
                return "arXiv search is not available."
            docs = self.a.arxiv.search(_arxiv_query(query))

        docs = docs[: self.a.results_per_search]
        if not docs:
            return "no results."
        lines = []
        for d in docs:
            doc_id = self._remember(d)
            known = " (already in the opportunity's evidence)" if d.url in self.known_urls else ""
            snippet = " ".join(d.text.split())[:220]
            lines.append(f"[{doc_id}] {d.published or 'date unknown'} | {d.title[:110]}{known}\n    {snippet}")
        return "\n".join(lines)

    def _read(self, doc_id, focus):
        doc = self.docs.get(str(doc_id or ""))
        if not doc:
            return f"error: unknown doc_id {doc_id!r}. Use an id from a search result."
        text = " ".join(doc.text.split())
        start = 0
        if focus:
            idx = text.lower().find(str(focus).lower()[:60])
            if idx >= 0:
                start = max(0, idx - 300)
        excerpt = text[start: start + self.a.read_chars]
        return f"[{doc_id}] {doc.title}\n{doc.url}\n...{excerpt}..."

    def _record(self, action):
        doc = self.docs.get(str(action.get("doc_id") or ""))
        if not doc:
            return "REJECTED: unknown doc_id."
        quote = str(action.get("quote", "")).strip()
        stance = action.get("stance") if action.get("stance") in STANCES else "supports"
        source_text = doc.title + "\n" + doc.text
        if doc.url in self.known_urls:
            return "REJECTED: this page is already part of the opportunity's evidence. Find an independent source."
        if not doc.first_party and not extract.lab_mentioned(self.lab, source_text):
            return f"REJECTED: this page never names {self.lab}, so it isn't evidence about them."
        if not extract.verify_quote(quote, source_text):
            self.rejected += 1
            return "REJECTED: quote not found word for word in the document. read() it and copy the exact text."
        key = extract.normalize(quote)
        if any(extract.normalize(e["quote"]) == key for e in self.evidence):
            return "REJECTED: already recorded."
        self.evidence.append({
            "url": doc.url, "title": doc.title, "published": doc.published,
            "source_type": "job_posting" if doc.first_party else doc.source,
            "quote": quote, "stance": stance, "note": str(action.get("note", "")).strip(),
        })
        return f"VERIFIED and recorded ({len(self.evidence)} piece(s) of evidence so far)."

    # -- bookkeeping -------------------------------------------------------------

    def _remember(self, doc):
        if doc.url in self.seen_urls:
            return self.seen_urls[doc.url]
        doc_id = f"d{len(self.docs) + 1}"
        self.docs[doc_id] = doc
        self.seen_urls[doc.url] = doc_id
        return doc_id

    def _log(self, n, action, observation):
        args = {k: action.get(k) for k in ("query", "doc_id", "focus", "quote", "stance", "verdict")
                if action.get(k)}
        self.steps.append({
            "n": n, "tool": action.get("tool"), "reasoning": str(action.get("reasoning", ""))[:300],
            "args": args, "observation": observation[:400],
        })
        self.history.append((n, action.get("tool"), args, observation))

    def _prompt(self, n):
        existing = "\n".join(
            f"- {s['url']}: \"{s['evidence_quote'][:160]}\"" for s in self.opp.get("signals", [])[:4]
        ) or "- none"
        history = []
        for i, (step, tool, args, obs) in enumerate(self.history):
            latest = i == len(self.history) - 1
            limit = 3500 if latest else (1200 if tool != "read" else 300)  # older reads shrink
            arg_text = ", ".join(f"{k}={str(v)[:120]!r}" for k, v in args.items())
            history.append(f"Step {step}: {tool}({arg_text})\n-> {obs[:limit]}")
        return PROMPT.format(
            lab=self.lab, domain=self.opp["domain"], product=self.opp["product"],
            headline=self.opp["headline"], existing=existing,
            steps_left=self.a.max_steps - n + 1, searches_left=self.a.max_searches - self.searches,
            history="\n\n".join(history) or "(nothing yet - start with the lab's job board or a web search)",
        )


def _products():
    return "\n".join(f"- {k}: {v}" for k, v in catalog.PRODUCTS.items())


def _rank_by_query(docs, query):
    words = [w for w in re.findall(r"[a-z0-9-]+", query.lower()) if len(w) > 2]
    if not words:
        return docs

    def score(d):
        title, body = d.title.lower(), d.text.lower()
        return sum(3 * (w in title) + (w in body) for w in words)

    ranked = sorted(docs, key=score, reverse=True)
    return [d for d in ranked if score(d) > 0]


def _arxiv_query(query):
    if ":" in query:
        return query  # already arXiv syntax
    words = [w for w in re.findall(r"[A-Za-z0-9-]+", query) if len(w) > 2][:6]
    return " AND ".join(f"all:{w}" for w in words) or "all:agent"
