"""
scoring.py

Combines skill overlap, semantic similarity, and section-aware relevance
signals into a single weighted ATS score (0-100), with a human-readable
explanation of why a resume scored the way it did.

Weights (skills matter most, per the original request that exact skill
matches should outweigh generic text similarity):
    skills_match          45%
    semantic_similarity    20%
    experience_relevance   15%
    project_relevance      10%
    education_relevance    10%
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skill_extraction import extract_skills

WEIGHTS = {
    "skills_match": 0.45,
    "semantic_similarity": 0.20,
    "experience_relevance": 0.15,
    "project_relevance": 0.10,
    "education_relevance": 0.10,
}

SECTION_HEADERS = {
    "experience": re.compile(
        r"(work experience|professional experience|experience)\s*[:\n]", re.IGNORECASE
    ),
    "project": re.compile(r"(projects?)\s*[:\n]", re.IGNORECASE),
    "education": re.compile(r"(education|academic background)\s*[:\n]", re.IGNORECASE),
}

DEGREE_TERMS = [
    "bachelor", "b.e", "b.tech", "be ", "btech", "bsc", "b.sc",
    "master", "m.tech", "mtech", "msc", "m.sc", "mba", "phd", "ph.d",
    "diploma", "associate degree",
]


def _extract_section(text: str, section: str) -> str:
    """Grab the text following a section header up to the next probable
    header, or return '' if no such header is found. Best-effort only --
    resumes are not standardized documents, so this degrades gracefully."""
    pattern = SECTION_HEADERS[section]
    match = pattern.search(text)
    if not match:
        return ""
    start = match.end()
    # crude cutoff: next blank-line-preceded all-caps-ish header, or 800 chars
    tail = text[start:start + 1500]
    next_header = re.search(r"\n[A-Z][A-Za-z ]{2,30}\n", tail)
    if next_header:
        return tail[:next_header.start()]
    return tail


def compute_skills_match(jd_skills: set, resume_skills: set):
    if not jd_skills:
        return 0.0, set(), set()
    matched = jd_skills & resume_skills
    missing = jd_skills - resume_skills
    score = (len(matched) / len(jd_skills)) * 100
    return round(score, 2), matched, missing


def compute_semantic_similarity(jd_text: str, resume_text: str) -> float:
    if not jd_text.strip() or not resume_text.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform([jd_text, resume_text])
    except ValueError:
        return 0.0
    sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    return round(float(sim) * 100, 2)


def compute_experience_relevance(resume_text: str, jd_skills: set) -> float:
    if not jd_skills:
        return 0.0
    section = _extract_section(resume_text, "experience")
    target_text = section if section else resume_text
    section_skills = extract_skills(target_text)
    overlap = jd_skills & section_skills
    score = (len(overlap) / len(jd_skills)) * 100
    # Slightly discount if we had to fall back to the whole resume
    # (less precise signal than a dedicated experience section).
    if not section:
        score *= 0.7
    return round(min(score, 100), 2)


def compute_project_relevance(resume_text: str, jd_skills: set) -> float:
    if not jd_skills:
        return 0.0
    section = _extract_section(resume_text, "project")
    if not section:
        return 0.0  # no project section found -- neutral, not penalized elsewhere
    section_skills = extract_skills(section)
    overlap = jd_skills & section_skills
    score = (len(overlap) / len(jd_skills)) * 100
    return round(min(score, 100), 2)


def compute_education_relevance(resume_text: str, jd_text: str) -> float:
    jd_lower = jd_text.lower()
    jd_requires_degree = any(term in jd_lower for term in DEGREE_TERMS)
    if not jd_requires_degree:
        return 100.0  # JD doesn't ask for a specific degree -- don't penalize
    resume_lower = resume_text.lower()
    has_degree = any(term in resume_lower for term in DEGREE_TERMS)
    return 100.0 if has_degree else 40.0


def generate_reason(matched, missing, skills_score, semantic_score,
                     exp_score, proj_score, edu_score) -> str:
    parts = []
    if matched:
        top_matched = sorted(matched)[:5]
        parts.append(f"matched {len(matched)} required skill(s) incl. {', '.join(top_matched)}")
    else:
        parts.append("matched no clearly identifiable required skills")

    if missing:
        top_missing = sorted(missing)[:3]
        parts.append(f"missing {', '.join(top_missing)}")

    if exp_score >= 50:
        parts.append("relevant experience section")
    if proj_score >= 50:
        parts.append("relevant project work")
    if edu_score < 100:
        parts.append("education requirement not clearly met")

    return "; ".join(parts).capitalize()


def score_resume(jd_text: str, resume_text: str, jd_skills: set):
    resume_skills = extract_skills(resume_text)

    skills_score, matched, missing = compute_skills_match(jd_skills, resume_skills)
    semantic_score = compute_semantic_similarity(jd_text, resume_text)
    exp_score = compute_experience_relevance(resume_text, jd_skills)
    proj_score = compute_project_relevance(resume_text, jd_skills)
    edu_score = compute_education_relevance(resume_text, jd_text)

    final_score = (
        skills_score * WEIGHTS["skills_match"]
        + semantic_score * WEIGHTS["semantic_similarity"]
        + exp_score * WEIGHTS["experience_relevance"]
        + proj_score * WEIGHTS["project_relevance"]
        + edu_score * WEIGHTS["education_relevance"]
    )

    reason = generate_reason(matched, missing, skills_score, semantic_score,
                              exp_score, proj_score, edu_score)

    return {
        "ats_score": round(final_score, 2),
        "score_breakdown": {
            "skills_match_score": skills_score,
            "semantic_similarity_score": semantic_score,
            "experience_relevance_score": exp_score,
            "project_relevance_score": proj_score,
            "education_relevance_score": edu_score,
        },
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
        "extracted_resume_skills": sorted(resume_skills),
        "short_reason_for_score": reason,
    }
