"""What we sell, which domains we cover, and which labs to watch.

The product and domain lists describe the offerings the radar targets
(Expert Decision Data, RL environments, professional-competence evaluations across
SWE, SRE, cybersecurity, workplace tasks and regulated sectors). Edit here to
retarget the radar; nothing else in the pipeline hard-codes these values.
"""

PRODUCTS = {
    "expert_decision_data": (
        "Expert Decision Data: expert decision traces - what a senior practitioner saw, "
        "which options they weighed and rejected, what they changed, and what followed. "
        "Used to train models on professional judgment (SFT / RL)."
    ),
    "rl_environment": (
        "RL environment: an interactive, stateful environment where a model takes actions "
        "(tools, terminals, live systems) and receives a verifiable reward."
    ),
    "evaluation": (
        "Evaluation: a professional-competence benchmark that measures expert-level "
        "performance in a domain, with rubric-based or verifiable grading."
    ),
}

# Keywords double as a cheap pre-filter: a document must mention at least one
# before we spend an LLM call on it.
DOMAINS = {
    "software_engineering": [
        "software engineering", "swe-bench", "coding agent", "code review", "pull request",
        "repository", "agentic coding", "debugging", "refactor",
    ],
    "site_reliability": [
        "site reliability", "sre", "incident", "on-call", "kubernetes", "observability",
        "root cause", "outage", "infrastructure", "devops",
    ],
    "cybersecurity": [
        "cybersecurity", "security", "vulnerability", "penetration", "exploit", "ctf",
        "threat", "red team", "malware",
    ],
    "workplace_collaboration": [
        "computer use", "browser", "spreadsheet", "enterprise workflow", "knowledge work",
        "office", "email", "slack", "collaboration",
    ],
    "healthcare": ["clinical", "medical", "healthcare", "patient", "diagnosis", "physician"],
    "life_sciences": ["drug", "biology", "protein", "life sciences", "pharma", "genomic"],
    "legal": ["legal", "law", "contract", "litigation", "attorney", "compliance"],
    "finance": ["finance", "financial", "banking", "trading", "accounting", "investment"],
}

# Signals that a lab is investing in training/evaluating agents at all.
DEMAND_KEYWORDS = [
    "reinforcement learning", "rl environment", "environment", "evaluation", "eval",
    "benchmark", "post-training", "training data", "expert", "agent", "agentic",
    "reward", "rubric", "human data",
]

# "aliases" decide attribution: a page counts as being about a lab only if it names one of them.
# Keep them to organisation names. Model and product names (Gemini, Llama, Claude, Grok, AWS,
# Copilot) appear in countless third-party papers and benchmarks that merely use those models.
# "jobs" = public job-board JSON feed (no key, no scraping). Only boards confirmed live are listed;
# labs without one are covered by web search.
LABS = [
    {"name": "OpenAI", "tier": "frontier", "aliases": ["openai"],
     "jobs": {"ats": "ashby", "slug": "openai"}},
    {"name": "Anthropic", "tier": "frontier", "aliases": ["anthropic"],
     "jobs": {"ats": "greenhouse", "slug": "anthropic"}},
    {"name": "Google DeepMind", "tier": "frontier", "aliases": ["deepmind", "google deepmind"]},
    {"name": "Meta", "tier": "frontier", "aliases": ["meta superintelligence", "meta ai", "meta"]},
    {"name": "xAI", "tier": "frontier", "aliases": ["xai"]},
    {"name": "Mistral AI", "tier": "emerging", "aliases": ["mistral"]},
    {"name": "Cohere", "tier": "emerging", "aliases": ["cohere"],
     "jobs": {"ats": "ashby", "slug": "cohere"}},
    {"name": "Thinking Machines Lab", "tier": "emerging", "aliases": ["thinking machines"]},
    {"name": "Reflection AI", "tier": "emerging", "aliases": ["reflection ai"]},
    {"name": "Amazon AGI", "tier": "enterprise", "aliases": ["amazon agi", "amazon"]},
    {"name": "Microsoft AI", "tier": "enterprise", "aliases": ["microsoft ai", "microsoft"]},
]

UNATTRIBUTED = "Unattributed"

# One query per angle: what they're hiring for, what they're publishing, what they ship.
LAB_QUERY_TEMPLATES = [
    "{lab} hiring reinforcement learning environments evaluations post-training",
    "{lab} research new agent benchmark evaluation",
    "{lab} model release system card agentic coding cybersecurity evaluation",
]

# Field-wide demand: new benchmarks and environments labs will want to climb.
ARXIV_QUERIES = [
    'abs:"reinforcement learning" AND abs:environment AND abs:agent',
    'abs:"software engineering" AND abs:agent AND abs:benchmark',
    'abs:incident AND abs:"root cause" AND abs:LLM',
    'abs:cybersecurity AND abs:agent AND abs:benchmark',
    'abs:legal AND abs:LLM AND abs:benchmark',
    'abs:clinical AND abs:LLM AND abs:evaluation',
    'abs:financial AND abs:LLM AND abs:agent',
]

# A job post is relevant only if it is about training or evaluating models.
JOB_KEYWORDS = [
    "reinforcement learning", "rl environment", "environments", "eval", "evaluation",
    "post-training", "posttraining", "benchmark", "verifiable", "reward", "human data",
    "training data", "data quality", "rlhf", "agentic",
]

SOURCE_TYPES = [
    "job_posting", "model_release", "eval_release", "research_paper",
    "blog_post", "partnership", "other",
]


def lab_names():
    return [lab["name"] for lab in LABS]


def lab_by_name(name):
    for lab in LABS:
        if lab["name"].lower() == (name or "").lower():
            return lab
    return None
