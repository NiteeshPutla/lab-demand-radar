from datetime import date

from radar.scoring import opportunity_score, recency_weight, signal_score

TODAY = date(2026, 12, 4)


def test_recency_halves_every_45_days_and_has_floor():
    assert recency_weight("2026-12-04", TODAY) == 1.0
    assert abs(recency_weight("2026-10-20", TODAY) - 0.5) < 1e-9
    assert recency_weight("2020-01-01", TODAY) == 0.15
    assert recency_weight(None, TODAY) == 0.6
    assert recency_weight("not-a-date", TODAY) == 0.6
    assert recency_weight("2027-01-01", TODAY) == 1.0  # future dates don't exceed 1


def test_specific_fresh_first_party_beats_vague_stale():
    strong = {"specificity": 5, "published": "2026-12-01", "source_type": "job_posting", "confidence": "high"}
    weak = {"specificity": 3, "published": "2026-06-01", "source_type": "blog_post", "confidence": "low"}
    assert signal_score(strong, "frontier", TODAY) > 3 * signal_score(weak, "frontier", TODAY)


def test_corroboration_raises_score_but_stays_below_one():
    assert opportunity_score([0.5, 0.5]) > opportunity_score([0.5])
    assert opportunity_score([0.9] * 10) < 1
    assert opportunity_score([]) == 0
