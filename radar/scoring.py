"""Step 3: score signals and roll them up into ranked opportunities."""

from datetime import date

SOURCE_WEIGHT = {
    "job_posting": 1.0,       # money is already allocated
    "model_release": 1.0,     # system cards show what they measure and where they fall short
    "eval_release": 0.95,
    "partnership": 0.9,
    "research_paper": 0.9,
    "blog_post": 0.8,
    "other": 0.6,
}
CONFIDENCE_WEIGHT = {"high": 1.0, "medium": 0.75, "low": 0.5}
TIER_WEIGHT = {"frontier": 1.0, "enterprise": 0.9, "emerging": 0.85, None: 0.5}
HALF_LIFE_DAYS = 45
UNKNOWN_DATE_WEIGHT = 0.6


def recency_weight(published, today):
    if not published:
        return UNKNOWN_DATE_WEIGHT
    try:
        age = (today - date.fromisoformat(published)).days
    except ValueError:
        return UNKNOWN_DATE_WEIGHT
    return max(0.15, min(1.0, 0.5 ** (max(age, 0) / HALF_LIFE_DAYS)))


def signal_score(signal, tier, today):
    spec = max(1, min(5, int(signal.get("specificity") or 1))) / 5
    return (
        spec
        * recency_weight(signal.get("published"), today)
        * SOURCE_WEIGHT.get(signal.get("source_type"), 0.6)
        * CONFIDENCE_WEIGHT.get(signal.get("confidence"), 0.5)
        * TIER_WEIGHT.get(tier, 0.5)
    )


def opportunity_score(signal_scores):
    """Noisy-OR: independent corroborating signals raise the score, but never past 1."""
    miss = 1.0
    for s in signal_scores:
        miss *= 1 - s
    return 1 - miss
