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


def test_keyword_matching_is_whole_word():
    from radar.extract import matched_terms, normalize, term_pattern

    p = term_pattern(["law", "sre", "eval", "evaluation", "rl environment", "environments"])
    assert not p.search(normalize("A security flaw; outlaws; medieval disrespect"))
    assert matched_terms(p, normalize("Our evals and SREs follow the law.")) == {"eval", "sre", "law"}
    # Overlapping terms count once: "rl environments" is not also "environments".
    assert matched_terms(p, normalize("Build RL environments")) == {"rl environment"}


def test_model_names_alone_do_not_attribute_a_lab():
    paper = "We evaluate Gemini, Llama, Claude and Grok on AWS with GitHub Copilot."
    for lab in ("Google DeepMind", "Meta", "Anthropic", "xAI", "Amazon AGI", "Microsoft AI"):
        assert not lab_mentioned(lab, paper), lab
    assert lab_mentioned("Google DeepMind", "Google DeepMind released Gemini 3.")


def test_keyword_matching_plurals_and_empty_list():
    from radar.extract import matched_terms, normalize, term_pattern

    p = term_pattern(["vulnerability", "policy", "day"])
    found = matched_terms(p, normalize("Triage vulnerabilities and policies; two days."))
    assert found == {"vulnerability", "policy", "day"}  # -ies maps back; vowel+y ("days") uses plain -s
    empty = term_pattern([])
    assert empty.search("anything at all") is None and matched_terms(empty, "anything") == set()
    assert term_pattern(["", "  "]).search("text") is None
