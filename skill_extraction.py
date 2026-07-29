"""
skill_extraction.py

Dynamic, JD-driven skill extraction. No hardcoded master skill list.

Approach
--------
1. Pull candidate 1-3 word phrases out of text using TF-IDF over n-grams
   (this ranks phrases by how distinctive/frequent they are in THIS document,
   not against a fixed dictionary).
2. Drop anything that's an English stopword or a generic business/noise word
   (a short exclusion list -- NOT a skill whitelist. Its job is to remove
   junk, not to define what counts as a skill).
3. Score what's left with `looks_like_skill()`, a heuristic that favors
   technical-shaped tokens (acronyms, CamelCase, dotted names like "Node.js",
   version numbers) over plain English nouns.
4. Normalize aliases/variants (JS -> JavaScript, etc.) so the same skill
   phrased two ways doesn't count as two different things.

This means the JD itself determines the vocabulary being compared -- swap
the JD and the extracted skill set changes automatically.
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

# ---------------------------------------------------------------------------
# Small, deliberately short lists. These are NOT a skills dictionary --
# they exist only to strip obvious junk, not to define what a "skill" is.
# ---------------------------------------------------------------------------

GENERIC_NOISE_WORDS = {
    "software", "good", "system", "systems", "platform", "platforms", "work",
    "works", "working", "team", "teams", "solution", "solutions", "ability",
    "abilities", "experience", "experiences", "responsibilities", "responsibility",
    "strong", "excellent", "knowledge", "understanding", "skills", "skill",
    "field", "role", "roles", "company", "business", "environment",
    "opportunity", "opportunities", "candidate", "candidates", "requirements",
    "requirement", "required", "preferred", "plus", "years", "year", "using",
    "use", "used", "including", "include", "includes", "etc", "various",
    "related", "new", "join", "join us", "looking", "position", "job",
    "description", "duties", "day", "ideal", "must", "should", "will",
    "ensure", "ensuring", "help", "helping", "support", "supporting",
    "communication", "communicate", "detail", "details", "oriented",
    "self", "motivated", "passion", "passionate", "fast", "paced", "great",
    "high", "quality", "product", "products", "customer", "customers",
    "client", "clients", "value", "values", "culture", "growth", "career",
}

# Alias / variant normalization: variant text (lowercase, cleaned) -> canonical form.
ALIASES = {
    "js": "javascript",
    "es6": "javascript",
    "py": "python",
    "reactjs": "react",
    "react.js": "react",
    "node": "node.js",
    "nodejs": "node.js",
    "ts": "typescript",
    "postgres": "postgresql",
    "postgres db": "postgresql",
    "postgresql database": "postgresql",
    "sql database": "sql",
    "sql databases": "sql",
    "mysql database": "mysql",
    "mongo": "mongodb",
    "mongo db": "mongodb",
    "k8s": "kubernetes",
    "aws cloud": "aws",
    "amazon web services": "aws",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "restful api": "rest api",
    "restful apis": "rest api",
    "rest apis": "rest api",
    "oop": "object oriented programming",
    "html5": "html",
    "css3": "css",
    "c sharp": "c#",
    "dotnet": ".net",
    ".net core": ".net",
}

_TOKEN_SPLIT_RE = re.compile(r"[,\n;|/•\u2022]+")
_CLEAN_RE = re.compile(r"[^a-z0-9\.\+#\- ]")


def clean_text(text: str) -> str:
    """Lowercase and strip punctuation, but keep characters that matter for
    tech terms: '.', '+', '#', '-' (Node.js, C++, C#, CI-CD)."""
    text = text.lower()
    text = _CLEAN_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_term(term: str) -> str:
    """Map a cleaned term to its canonical alias, if one exists."""
    term = term.strip()
    return ALIASES.get(term, term)


def looks_like_skill(term: str, raw_text: str) -> bool:
    """
    Heuristic filter: does this term look like a real skill/tool/tech term
    rather than ordinary English?

    A term qualifies if it shows ANY of these technical signals:
      - contains a digit (python3, html5, es6)
      - contains a tech-y special char (node.js, c++, c#, ci/cd)
      - appears capitalized mid-sentence in the ORIGINAL text (JavaScript,
        Docker, React) -- a strong signal of a proper-noun tool/tech name
      - is a short all-caps acronym in the original text (SQL, AWS, API, ML)
      - is a known alias (already validated as tech by definition)

    Plain lowercase English phrases with no such signal are rejected, even
    if they were frequent in the document -- that's what filters out
    "good communication" style noise without needing a whitelist.
    """
    if term in ALIASES or term in ALIASES.values():
        return True

    # Digit or tech-punctuation anywhere in the term is a strong, reliable
    # signal (python3, node.js, c++) -- accept immediately, even for
    # multi-word phrases, since these can't be accidental noise.
    if re.search(r"\d", term) or re.search(r"[\.\+#]", term):
        return True

    # Reject if the term itself, or any individual word in a multi-word
    # phrase, is a known noise word. This has to actually reject (not just
    # fall through) or phrases like "good communication" slip past because
    # the two-word phrase as a whole was never in the noise set.
    words = term.split()
    if term in GENERIC_NOISE_WORDS or any(w in GENERIC_NOISE_WORDS for w in words):
        return False

    # Capitalization / acronym signal against the raw (original-case) text.
    # Only trusted for terms that are NOT at the start of a line or bullet --
    # "- Good communication..." capitalizes "Good" for sentence-case reasons,
    # not because it's a proper-noun tech term, so line-initial capitals are
    # ignored here.
    escaped = re.escape(term)
    pattern = re.compile(escaped, re.IGNORECASE)
    for match in pattern.finditer(raw_text):
        matched_text = match.group(0)
        idx = match.start()

        # Walk back over spaces/bullets/dashes to find the true preceding
        # character, so we know if this term starts a line/bullet.
        look = idx - 1
        while look >= 0 and raw_text[look] in " \t-\u2022*":
            look -= 1
        line_initial = look < 0 or raw_text[look] in ".\n:"

        if line_initial:
            continue  # don't trust capitalization here; check next occurrence

        if matched_text.isupper() and 2 <= len(matched_text) <= 6:
            return True  # acronym: SQL, AWS, API
        if any(c.isupper() for c in matched_text[1:]):
            return True  # internal capital: JavaScript, GraphQL
        if matched_text[0].isupper() and len(matched_text) > 2:
            return True  # capitalized mid-sentence proper noun

    return False


def extract_candidate_terms(cleaned_text: str) -> list:
    """
    Extract ALL 1-3 word candidate phrases with nonzero TF-IDF weight
    within the document itself. Deliberately unranked/untruncated here --
    truncation happens AFTER the skill-like filter in extract_skills(),
    not before. Truncating first is a bug: for a single document, most
    single-word terms tie on score (constant IDF), so a naive top-N cutoff
    drops real skills like "postgresql" or "redis" purely because they
    lost an alphabetical tiebreak, before the filter even sees them.
    """
    if not cleaned_text.strip():
        return []

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\.\+#\-]*\b",
        max_features=1000,
    )
    try:
        tfidf = vectorizer.fit_transform([cleaned_text])
    except ValueError:
        return []  # empty vocabulary (e.g. text was all stopwords)

    scores = tfidf.toarray()[0]
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
    return [t for t, s in ranked if s > 0]


def extract_skills(text: str, max_terms: int = 60) -> set:
    """
    Full pipeline: clean -> ALL candidate n-grams -> skill-like filter ->
    alias normalization -> dedupe -> cap at max_terms (highest-weight
    skills first, applied only after filtering). Works identically for JD
    text and resume text -- the JD is just another document run through
    the same extractor, which is what makes the comparison JD-driven
    rather than dictionary-driven.
    """
    if not text or not text.strip():
        return set()

    cleaned = clean_text(text)
    candidates = extract_candidate_terms(cleaned)  # already ranked, unfiltered

    skills = []
    seen = set()
    for term in candidates:
        if not looks_like_skill(term, text):
            continue
        normalized = normalize_term(term)
        if normalized in seen:
            continue
        seen.add(normalized)
        skills.append(normalized)
        if len(skills) >= max_terms:
            break

    return set(skills)
