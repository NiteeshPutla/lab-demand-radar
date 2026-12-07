# Lab Demand Radar

**Live:** https://niteeshputla.github.io/lab-demand-radar/ · updated every night by GitHub Actions

Finds public evidence that AI labs need **expert decision data, RL environments or evaluations**,
maps each piece of evidence to one specific offering, ranks the results, and then sends an **agent**
to check the top opportunities. The question it answers each morning:
*which lab should we talk to today, about what, and why?*

It's built in two parts on purpose. Collecting and scoring evidence is a **fixed pipeline**: every page
goes through the same steps, so the output is predictable, cheap and auditable. Checking the top
opportunities is an **agent**, where open-ended investigation is worth the extra cost: the model
decides what to search, what to read and when it has enough.

Each opportunity on the dashboard shows:

- the **lab**, the **domain** (SRE, cybersecurity, legal, ...) and the **product** (Expert Decision Data / RL environment / evaluation)
- a **specific offering**, e.g. "stateful Kubernetes incident-response environment with reward from verified service recovery", not just "SRE data"
- the **likely buyer**, the **reason it matters now**, and an **outreach opener** you can copy
- the **evidence**: a verbatim quote with a link, what the source says, what the model infers, and what would prove it wrong
- for the top 5, the **agent's verdict** (corroborated / weakened / inconclusive), the new evidence it found, and a step-by-step trace of what it did

## Why a grounding check matters here

A growth agent that makes up evidence is worse than having no agent: one invented quote in an email to a
frontier lab costs credibility you can't win back. So the LLM proposes and the code checks:

| Guard | What it does |
|---|---|
| **Quote guard** | The evidence quote must appear word for word in the fetched page (after normalising whitespace, case, curly quotes and dashes; quotes with an ellipsis are checked piece by piece, in order). Quotes that fail are dropped, counted and shown on the dashboard. |
| **Attribution guard** | If the model says a signal is about Lab X but the page never names Lab X (checked with word boundaries, so "metadata" isn't "Meta"), the signal becomes *Unattributed*. |
| **Specificity floor** | The model rates each signal 1–5; anything below 3 ("we use RL") is dropped before it reaches a human. |
| **Schema + enum validation** | Structured output against a JSON schema; unknown products, labs or signal IDs in the mapping step are discarded. |

Generated content is checked against its source before anyone sees it, rather than being trusted by default.

## How it works

```
Lab job boards (Greenhouse/Ashby JSON) ───────┐
Tavily (per lab: research, releases)  ────────┤
arXiv (field-wide: new benchmarks/envs)  ─────┼─► dedupe ─► keyword gate ─► Gemini extract ─► quote + attribution guards
                                               │                              (≤3 signals/page)          │
                                               │                                                          ▼
          rank (noisy-OR) ◄─ score ◄─ Gemini map to one offering (batched per lab) ◄─ verified signals
                │
                ▼
     deep-dive agent on the top 5 ──► docs/data/signals.json
        │
        └─► static dashboard on GitHub Pages (no backend, no cold start, no API keys in the browser)
```

**Scoring:** `signal = specificity × recency × source type × confidence × lab tier`.
Recency halves every 45 days. Job posts and system cards count more than blog posts, because a job post
means the budget is already allocated. Signals are grouped by (lab, domain, product), and the group
score is `1 − ∏(1 − sᵢ)`, so independent corroborating signals raise it without one noisy source
dominating.

## The deep-dive agent

For each of the top 5 opportunities, the agent runs a loop. Each turn, Gemini looks at the
opportunity, its remaining budget and everything it has seen so far, and picks one action:

| Tool | What it does |
|---|---|
| `search_job_board(query)` | The lab's own open roles matching keywords: the strongest first-hand evidence |
| `search_web(query)` | Web search over the last year: lab blogs, papers, system cards, interviews |
| `search_arxiv(query)` | Recent arXiv papers |
| `read(doc_id, focus)` | Read a result in full, optionally jumping to a phrase |
| `record_evidence(doc_id, quote, stance, note)` | Record a quote that *supports* or *contradicts* the opportunity |
| `finish(verdict, summary)` | Stop with *corroborated*, *weakened* or *inconclusive* |

The model decides; the code decides what counts as evidence:

- **Same quote guard, with feedback.** A recorded quote must appear word for word in the page. If it
  doesn't, the agent is told why, so it can read the page and try again; rejections are counted.
- **Independent evidence only.** Pages already behind the opportunity are refused, and so is any page
  that never names the lab (except the lab's own job board).
- **Grounded verdicts.** "Corroborated" needs at least one verified supporting quote, "weakened" at
  least one verified contradicting one. Otherwise the code downgrades the verdict to "inconclusive",
  and the dashboard shows that it did.
- **Budgets.** 8 steps and 4 searches per opportunity; a failing tool becomes an observation, not a crash.
- **No silent re-ranking.** The verdict is shown next to the score but doesn't change it. Letting the
  agent move rankings should wait until it has been measured against a labelled set.

Every step (tool, arguments, one-line reasoning, result) is saved and shown on the dashboard, so you can
see exactly how the agent reached its verdict.

**Sources are APIs, never scraped pages.** GitHub Actions runners share datacenter IPs that sites like
Cloudflare often block, so the nightly job only calls JSON/XML APIs: the labs' public job-board feeds
(Anthropic and xAI on Greenhouse, OpenAI and Cohere on Ashby), Tavily (which fetches pages from its own
infrastructure), and the arXiv API. Job posts are first-party: the lab and source type come from the
board, not the model, and they get the highest source weight because the budget is already allocated.

**Reliability choices**

- Failures are loud. Errors show as a warning on the Actions run, and if every source fails the run goes red, so GitHub emails you, while the dashboard keeps the last good data. The dashboard also shows when the last scan ran and links to that Actions run.
- Every search, page and LLM call is isolated, so one failure is recorded in the run report and the run carries on.
- Output is written atomically, and **an empty run never overwrites a good file**. A bad night leaves yesterday's dashboard up.
- There's a disk cache for searches (20 h TTL) and LLM calls (keyed by prompt and model), and Actions keeps it between runs, so pages that haven't changed cost nothing.
- Retries with backoff honour `Retry-After`, and a throttle keeps calls under Gemini free-tier limits.
- Zero runtime dependencies (standard library only), so the nightly job has nothing to install or break.

## Run it

Needs Python 3.9 or newer; there is nothing to install.

```bash
cp .env.example .env            # add TAVILY_API_KEY and GOOGLE_API_KEY
python -m radar run --dry-run   # search + filter only, no LLM spend: see which pages would be analysed
python -m radar run             # full scan -> docs/data/signals.json
python -m radar run --labs "OpenAI,Anthropic" --time-range week
python -m radar run --deep-dive 3 --deep-dive-steps 6   # fewer/shorter agent investigations (0 = off)
cd docs && python -m http.server 8000   # open http://localhost:8000
```

Tests (fake search and fake LLM, so they need no network): `pip install pytest && python -m pytest -q`

## Deploy (about 5 minutes)

1. Push to GitHub as `lab-demand-radar`.
2. **Settings → Secrets and variables → Actions**: add `TAVILY_API_KEY` and `GOOGLE_API_KEY`.
3. **Settings → Pages**: deploy from branch `main`, folder `/docs`.
4. **Actions → radar → Run workflow** for the first scan. After that it runs at 06:00 IST every day.

## Layout

```
radar/catalog.py    what we sell, domains, labs, queries          (edit this to retarget)
radar/sources.py    job boards (Greenhouse, Ashby), Tavily, arXiv: clients and parsers
radar/extract.py    extraction prompt, quote and attribution guards
radar/mapping.py    signal -> specific offering, buyer, opener
radar/scoring.py    recency, weights, noisy-OR
radar/deepdive.py   the agent: tools, loop, budgets, evidence guards, grounded verdicts
radar/pipeline.py   orchestration, failure isolation, run report, atomic output
docs/index.html     dashboard (single file, no build step)
tests/              guards, scoring, parsers, end-to-end pipeline with fakes
```

## What I'd build next with the growth team

1. **A labelled eval set for the extractor and the agent.** Have a few hundred pages marked "real signal / noise" by the growth team, then track precision and recall for each prompt or model change, the same way I validated an LLM review gate against 1,200 labelled examples.
2. **Closing the loop.** Log which openers got replies and meetings, and feed that back into the weights for source type and domain.
3. **Delivery where the team works**: a daily Slack digest, and CRM records created for new high-confidence opportunities.
4. **More sources**: job boards for the remaining labs, lab GitHub organisations (new eval harnesses), conference talks, and benchmark leaderboards where a lab is stuck.

Built by [Niteesh Putla](https://github.com/NiteeshPutla).
