from radar.extract import lab_mentioned, verify_quote

SOURCE = """We're hiring a Research Engineer, RL Environments. You will build stateful
environments for multi-turn tool use in Kubernetes incident response, where the
reward comes from verified service recovery. Anthropic’s post-training team owns this work."""


def test_exact_quote_passes():
    assert verify_quote("build stateful environments for multi-turn tool use in Kubernetes incident response", SOURCE)


def test_whitespace_case_and_curly_quotes_are_normalised():
    assert verify_quote("ANTHROPIC'S POST-TRAINING   TEAM owns this work", SOURCE)


def test_ellipsis_pieces_must_appear_in_order():
    assert verify_quote("We're hiring a Research Engineer ... reward comes from verified service recovery", SOURCE)
    assert not verify_quote("reward comes from verified service recovery ... We're hiring a Research Engineer", SOURCE)


def test_fabricated_quote_is_rejected():
    assert not verify_quote("build stateful environments for cybersecurity red-team exercises", SOURCE)


def test_too_short_or_empty_quote_is_rejected():
    assert not verify_quote("Kubernetes", SOURCE)
    assert not verify_quote("", SOURCE)
    assert not verify_quote("We're hiring a Research Engineer ... tool", SOURCE)


def test_lab_mention_uses_word_boundaries():
    assert lab_mentioned("Anthropic", SOURCE)
    assert not lab_mentioned("Meta", "We store metadata about each run.")
    assert lab_mentioned("Meta", "Meta Superintelligence Labs released a new eval.")
    assert not lab_mentioned("Not A Lab", SOURCE)
