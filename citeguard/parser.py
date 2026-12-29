"""Citation extraction, DOI parsing, and text normalization utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

DOI_REGEX = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
YEAR_REGEX = re.compile(r"\b((?:18|19|20)\d{2})\b")
QUOTED_TITLE_REGEX = re.compile(r'["\u201c]([^"\u201d]{12,240})["\u201d]')
STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over",
    "about", "under", "between", "through", "using", "based", "study",
    "journal", "press", "university", "proceedings", "conference", "review",
    "vol", "issue", "pages", "doi", "http", "https", "org", "www",
}


@dataclass(frozen=True)
class ParsedCitation:
    raw: str
    doi: Optional[str]
    claimed_title: Optional[str]
    claimed_year: Optional[int]
    claimed_author_tokens: List[str]


def clean_doi(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.I)
    cleaned = cleaned.rstrip(".,;)]}")
    return cleaned


def normalize_tokens(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [t for t in tokens if len(t) > 2 and t not in STOPWORDS]


def jaccard_similarity(text_a: str, text_b: str) -> float:
    sa = set(normalize_tokens(text_a))
    sb = set(normalize_tokens(text_b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def title_containment(claimed_title: str, resolved_title: str) -> float:
    """Measure how much of the claimed title appears in the resolved title (and vice versa)."""
    sa = set(normalize_tokens(claimed_title))
    sb = set(normalize_tokens(resolved_title))
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    return max(inter / len(sa), inter / len(sb))


def extract_claimed_year(raw: str) -> Optional[int]:
    # Strip DOI before searching for publication years so DOI suffixes (e.g. 10.1038/s41586-020-...)
    # do not shadow an explicit year.
    without_doi = DOI_REGEX.sub(" ", raw)
    matches = YEAR_REGEX.findall(without_doi)
    if not matches:
        return None
    return int(matches[0])


def extract_claimed_title(raw: str) -> Optional[str]:
    m = QUOTED_TITLE_REGEX.search(raw)
    if m:
        return m.group(1).strip()

    without_doi = DOI_REGEX.sub(" ", raw)
    without_doi = re.sub(r"https?://\S+", " ", without_doi)
    # Common academic format: Author (Year). Title. Venue. OR Author, Year. Title. Venue.
    year_split = re.split(
        r"(?:\(\s*(?:18|19|20)\d{2}[a-z]?\s*\)\.?\s*|(?:,\s*|\b)(?:18|19|20)\d{2}[a-z]?\.\s+)",
        without_doi,
        maxsplit=1,
    )
    if len(year_split) == 2 and len(year_split[1].strip()) >= 12:
        candidate = year_split[1].strip().split(".")[0].strip()
        if len(candidate) >= 12:
            return candidate

    cleaned = re.sub(r"\s+", " ", without_doi).strip(" .,;:-")
    return cleaned if len(cleaned) >= 12 else None


def extract_author_tokens(raw: str) -> List[str]:
    without_doi = DOI_REGEX.sub(" ", raw)
    without_doi = re.sub(r"https?://\S+", " ", without_doi)
    # Take the prefix before the year (parenthesized or bare) or first quote as likely author string
    prefix = re.split(
        r"\(\s*(?:18|19|20)\d{2}|(?:,\s*|\b)(?:18|19|20)\d{2}[a-z]?\b|[\"'\u201c]",
        without_doi,
        maxsplit=1,
    )[0]
    prefix = prefix.strip()
    if not prefix or len(prefix) > 160:
        return []
    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", prefix)
    skip = {"and", "eds", "ed", "et", "al", "doi", "vol", "no", "pp"}
    return [w.lower() for w in words if w.lower() not in skip][:8]


def parse_citation(raw_input: str) -> ParsedCitation:
    raw = str(raw_input or "").strip()
    doi_match = DOI_REGEX.search(raw)
    doi = clean_doi(doi_match.group(1)) if doi_match else None
    return ParsedCitation(
        raw=raw,
        doi=doi,
        claimed_title=extract_claimed_title(raw),
        claimed_year=extract_claimed_year(raw),
        claimed_author_tokens=extract_author_tokens(raw),
    )


def extract_citations_from_text(document_text: str) -> List[str]:
    """Extract candidate citations or bibliographic lines from free-form text or reference lists."""
    lines = [ln.strip() for ln in (document_text or "").splitlines() if ln.strip()]
    results: List[str] = []
    seen = set()
    for ln in lines:
        cleaned = re.sub(r"^\s*(?:\[\d+\]|\d+[.)]|[-*])\s*", "", ln).strip()
        if not cleaned or len(cleaned) < 10:
            continue
        has_doi = bool(DOI_REGEX.search(cleaned))
        has_year = bool(YEAR_REGEX.search(cleaned))
        if has_doi or has_year or len(lines) <= 20:
            if cleaned not in seen:
                seen.add(cleaned)
                results.append(cleaned)
    return results
