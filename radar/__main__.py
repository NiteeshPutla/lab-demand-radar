"""CLI: python -m radar run [options]"""

import argparse
import json
import logging
import os
import sys

from . import catalog, pipeline
from .cache import DiskCache
from .llm import GeminiLLM
from .deepdive import DeepDiveAgent
from .sources import ArxivSource, JobBoardSource, TavilySource


def load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def github_run_url():
    """Link to the Actions run that produced the data (set automatically inside Actions)."""
    server, repo, run_id = (os.environ.get(k) for k in
                            ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    return f"{server}/{repo}/actions/runs/{run_id}" if server and repo and run_id else None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="radar", description="Lab Demand Radar")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="scan sources and write ranked opportunities")
    r.add_argument("--labs", help="comma-separated subset, e.g. 'OpenAI,Anthropic'")
    r.add_argument("--out", default="docs/data/signals.json")
    r.add_argument("--cache-dir", default=".cache")
    r.add_argument("--time-range", default="month", choices=["day", "week", "month", "year"])
    r.add_argument("--max-docs-per-lab", type=int, default=6)
    r.add_argument("--min-specificity", type=int, default=3)
    r.add_argument("--no-arxiv", action="store_true")
    r.add_argument("--deep-dive", type=int, default=5, metavar="N",
                   help="let the agent investigate the top N opportunities (0 = off)")
    r.add_argument("--deep-dive-steps", type=int, default=8, help="max agent steps per opportunity")
    r.add_argument("--dry-run", action="store_true", help="collect and filter only; no LLM calls")
    r.add_argument("--allow-empty", action="store_true", help="overwrite output even if empty")
    r.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_dotenv()

    labs = catalog.lab_names()
    if args.labs:
        wanted = [x.strip() for x in args.labs.split(",") if x.strip()]
        unknown = [x for x in wanted if not catalog.lab_by_name(x)]
        if unknown:
            parser.error(f"unknown lab(s): {', '.join(unknown)}. Known: {', '.join(labs)}")
        labs = [catalog.lab_by_name(x)["name"] for x in wanted]

    tavily_key = os.environ.get("TAVILY_API_KEY")
    gemini_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    model = os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash"  # blank in .env -> default
    missing = [n for n, v in (("TAVILY_API_KEY", tavily_key),) if not v]
    if not args.dry_run and not gemini_key:
        missing.append("GOOGLE_API_KEY")
    if missing:
        parser.error(f"missing environment variable(s): {', '.join(missing)} (see .env.example)")

    source_cache = DiskCache(os.path.join(args.cache_dir, "sources"), ttl_seconds=20 * 3600)
    llm_cache = DiskCache(os.path.join(args.cache_dir, "llm"))
    config = pipeline.Config(
        labs=labs, use_arxiv=not args.no_arxiv, max_docs_per_lab=args.max_docs_per_lab,
        min_specificity=args.min_specificity, time_range=args.time_range, model=model,
        deep_dive_top=args.deep_dive,
    )
    llm = None if args.dry_run else GeminiLLM(
        gemini_key, model, min_interval=float(os.environ.get("RADAR_LLM_MIN_INTERVAL") or "4"),
        cache=llm_cache,
    )
    web = TavilySource(tavily_key, time_range=args.time_range, cache=source_cache)
    arxiv = ArxivSource(cache=source_cache)
    jobs = JobBoardSource(cache=source_cache)
    agent = None if llm is None or args.deep_dive <= 0 else DeepDiveAgent(
        llm, web=TavilySource(tavily_key, time_range="year", cache=source_cache),  # wider window for checking
        arxiv=arxiv, jobs=jobs, max_steps=args.deep_dive_steps,
    )
    result = pipeline.run(
        config,
        web=web,
        arxiv=arxiv,
        jobs=jobs,
        agent=agent,
        llm=llm,
        dry_run=args.dry_run,
        run_url=github_run_url(),
    )

    meta = result["meta"]
    counts = meta["counts"]
    print(json.dumps(counts, indent=2), file=sys.stderr)
    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    if meta["error_count"] and in_actions:
        # Surfaces as a yellow annotation on the run instead of failing quietly.
        print(f"::warning::{meta['error_count']} source/LLM errors this run; first: "
              f"{meta['errors'][0]['stage']} - {meta['errors'][0]['error'][:150]}")
    if counts["documents"] == 0 and meta["error_count"]:
        print("Every source failed; leaving the published data untouched.", file=sys.stderr)
        return 2  # red run -> GitHub emails the repo owner
    if args.dry_run:
        for d in result["documents"]:
            print(f"[{d['lab_hint'] or 'arXiv'}] {d['published'] or '----------'}  {d['title'][:90]}")
        return 0
    if llm is not None:
        print(f"LLM calls made this run: {llm.calls}", file=sys.stderr)
    written = pipeline.write_output(args.out, result, allow_empty=args.allow_empty)
    if counts["deep_dives"]:
        print(f"Agent: {counts['deep_dives']} deep dives, {counts['agent_steps']} steps, "
              f"{counts['agent_evidence_verified']} quotes verified, {counts['agent_quotes_rejected']} rejected; "
              f"{counts['agent_corroborated']} corroborated, {counts['agent_weakened']} weakened, "
              f"{counts['agent_inconclusive']} inconclusive", file=sys.stderr)
    print(f"{'Wrote' if written else 'Kept previous'} {args.out}: "
          f"{counts['opportunities']} opportunities from {counts['signals_verified']} verified signals "
          f"({counts['quotes_rejected']} quotes rejected)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
