"""Step 1: pull buying signals out of a document, then check them against the source.

Two guards run on every signal the model returns:
  * quote guard - the evidence quote must appear verbatim in the source text
    (after normalising whitespace, case, curly quotes and dashes);
  * attribution guard - the lab the model names must be mentioned in the source.
Signals that fail the quote guard are dropped and counted, so the dashboard can
show how often the model tried to invent evidence.
"""

import re
import unicodedata

from . import catalog

SYSTEM = """You are a demand analyst for a company that sells three things to AI labs and large enterprises:
{products}

Read ONE source document and extract concrete buying signals: evidence that a specific organisation is
building, hiring for, training on, or evaluating a capability that one of those products would serve.

Rules:
- evidence_quote must be copied EXACTLY from the document, 40-300 characters, one contiguous passage.
  Never paraphrase inside evidence_quote. If you cannot quote it, do not report the signal.
- observation states only what the evidence says. inferred_need is your inference about the capability
  gap, and must be phrased as an inference (e.g. "Suggests ...").
- lab must be one of the allowed names and must be the organisation the evidence is about. Use
  "Unattributed" for field-wide research not tied to one of those organisations.
- specificity (1-5): 1 = generic ("we use RL"); 3 = names a capability area and task type
  ("agentic coding on large repositories"); 5 = names a concrete task, failure mode, environment or eval
  ("multi-turn tool use during Kubernetes incident response, graded on service recovery").
- Generic hiring or marketing language is not a signal. Return an empty list when nothing is specific.
- Return at most 3 signals, most specific first."""

PROMPT = """Document
URL: {url}
Title: {title}
Published: {published}
Search context: {lab_hint}

<document>
{text}
</document>"""


def schema():
    return {
        "type": "OBJECT",
        "properties": {
            "signals": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "lab": {"type": "STRING", "enum": catalog.lab_names() + [catalog.UNATTRIBUTED]},
                        "source_type": {"type": "STRING", "enum": catalog.SOURCE_TYPES},
                        "evidence_quote": {"type": "STRING"},
                        "observation": {"type": "STRING"},
                        "inferred_need": {"type": "STRING"},
                        "domain": {"type": "STRING", "enum": list(catalog.DOMAINS)},
                        "specificity": {"type": "INTEGER"},
                    },
                    "required": ["lab", "source_type", "evidence_quote", "observation",
                                 "inferred_need", "domain", "specificity"],
                },
            }
        },
        "required": ["signals"],
    }


def system_prompt():
    products = "\n".join(f"- {k}: {v}" for k, v in catalog.PRODUCTS.items())
    return SYSTEM.format(products=products)


def extract_signals(doc, llm):
    prompt = PROMPT.format(
        url=doc.url, title=doc.title, published=doc.published or "unknown",
        lab_hint=f"results for {doc.lab_hint}" if doc.lab_hint else "field-wide research",
        text=doc.text,
    )
    result = llm.generate_json(system_prompt(), prompt, schema())
    signals = result.get("signals", []) if isinstance(result, dict) else []
    return [s for s in signals if isinstance(s, dict)][:3]


# --- guards -----------------------------------------------------------------

_TRANSLATE = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", " ": " ",
})
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*")
MIN_QUOTE_CHARS = 25
MIN_PIECE_CHARS = 12


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").translate(_TRANSLATE).lower()
    text = re.sub(r"[*_`#>]+", " ", text)  # markdown noise from scraped pages
    return " ".join(text.split())


def verify_quote(quote, source_text):
    """True if every piece of the quote (split on ellipses) appears in the source, in order."""
    quote_n = normalize(quote).strip(" \"'")
    if len(quote_n) < MIN_QUOTE_CHARS:
        return False
    source_n = normalize(source_text)
    pieces = [p.strip(" \"'.,;:") for p in _ELLIPSIS.split(quote_n)]
    pieces = [p for p in pieces if p]
    if not pieces or any(len(p) < MIN_PIECE_CHARS for p in pieces):
        return False
    pos = 0
    for piece in pieces:
        idx = source_n.find(piece, pos)
        if idx < 0:
            return False
        pos = idx + len(piece)
    return True


class TermMatcher:
    """Whole-word matcher for keyword lists ("law" must not match "flaw").

    Plurals: a trailing "s" is allowed, and a term ending in consonant + "y" also matches its "-ies"
    form ("vulnerability" -> "vulnerabilities"), reported as the original term. Longer forms are tried
    first, so "rl environment" is one match, not also "environment". An empty list matches nothing.
    """

    def __init__(self, terms):
        self._canonical = {}
        for term in (t.strip().lower() for t in terms):
            if term:
                self._canonical[term] = term
        for term in list(self._canonical):
            if len(term) > 1 and term.endswith("y") and term[-2] not in "aeiou":
                self._canonical.setdefault(term[:-1] + "ies", term)  # a real term of that spelling wins
        forms = sorted(self._canonical, key=len, reverse=True)
        alts = "|".join(re.escape(f) for f in forms)
        self._pattern = re.compile(rf"(?<![a-z0-9])({alts})s?(?![a-z0-9])") if forms else None

    def search(self, text):
        """First match in already-normalized text, or None."""
        return self._pattern.search(text) if self._pattern else None

    def found(self, text):
        """The distinct original terms found in already-normalized text."""
        if not self._pattern:
            return set()
        return {self._canonical[m] for m in self._pattern.findall(text)}


def term_pattern(terms):
    return TermMatcher(terms)


def matched_terms(matcher, text):
    return matcher.found(text)


def lab_mentioned(lab_name, source_text):
    lab = catalog.lab_by_name(lab_name)
    if not lab:
        return False
    text = normalize(source_text)
    names = [lab["name"].lower()] + lab["aliases"]
    return any(re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", text) for n in names)
