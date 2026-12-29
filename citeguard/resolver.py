"""Live Crossref and OpenAlex academic metadata resolver with retry and pluggable transport."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .parser import jaccard_similarity

DEFAULT_CONTACT_EMAIL = "citeguard-fagi@chuktaiwai.ltd"
CROSSREF_API_BASE = "https://api.crossref.org/works"
OPENALEX_API_BASE = "https://api.openalex.org/works"


@dataclass
class ResolvedWork:
    found: bool
    source: str
    doi: Optional[str] = None
    title: str = ""
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    venue: str = ""
    url: Optional[str] = None
    similarity: Optional[float] = None
    http_status: int = 0
    error: Optional[str] = None
    latency_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "found": self.found,
            "source": self.source,
            "doi": self.doi,
            "title": self.title,
            "authors": self.authors,
            "year": self.year,
            "venue": self.venue,
            "url": self.url,
            "similarity": self.similarity,
            "http_status": self.http_status,
            "error": self.error,
            "latency_ms": self.latency_ms,
        }


HttpFetcher = Callable[[str, Dict[str, str], float], Tuple[int, Optional[Dict[str, Any]], Optional[str]]]


def default_http_fetch(url: str, headers: Dict[str, str], timeout: float = 8.0) -> Tuple[int, Optional[Dict[str, Any]], Optional[str]]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), None
    except urllib.error.HTTPError as exc:
        return exc.code, None, f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        return 0, None, f"URLError: {exc.reason}"
    except TimeoutError:
        return 0, None, "timeout"
    except Exception as exc:
        return 0, None, str(exc)


class AcademicMetadataResolver:
    """Queries Crossref and OpenAlex over standard HTTPS with deterministic mocking support."""

    def __init__(
        self,
        contact_email: str = DEFAULT_CONTACT_EMAIL,
        timeout_sec: float = 8.0,
        fetcher: Optional[HttpFetcher] = None,
    ) -> None:
        self.contact_email = contact_email
        self.timeout_sec = timeout_sec
        self.fetcher = fetcher or default_http_fetch
        self._headers = {
            "User-Agent": f"CiteGuard-FAGI/0.1.0 (https://github.com/chuktaiwai/citeguard-fagi; mailto:{contact_email})",
            "Accept": "application/json",
        }

    def query_crossref_doi(self, doi: str) -> ResolvedWork:
        t0 = time.perf_counter()
        url = f"{CROSSREF_API_BASE}/{urllib.parse.quote(doi, safe='')}"
        status, payload, err = self.fetcher(url, self._headers, self.timeout_sec)
        ms = int((time.perf_counter() - t0) * 1000)
        msg = (payload or {}).get("message") if isinstance(payload, dict) else None
        if status != 200 or not isinstance(msg, dict):
            return ResolvedWork(found=False, source="crossref", http_status=status, error=err, latency_ms=ms)

        raw_title = msg.get("title")
        title = raw_title[0] if isinstance(raw_title, list) and raw_title else (raw_title or "")
        authors = []
        for a in (msg.get("author") or [])[:8]:
            name = " ".join(p for p in [a.get("given"), a.get("family")] if p).strip()
            if name:
                authors.append(name)
        year = None
        for key in ("issued", "published-print", "published-online", "created"):
            parts = ((msg.get(key) or {}).get("date-parts") or [[]])[0]
            if parts and isinstance(parts[0], int):
                year = parts[0]
                break
        raw_venue = msg.get("container-title")
        venue = raw_venue[0] if isinstance(raw_venue, list) and raw_venue else (raw_venue or "")
        resolved_doi = msg.get("DOI") or doi
        return ResolvedWork(
            found=True,
            source="crossref",
            doi=resolved_doi,
            title=str(title).strip(),
            authors=authors,
            year=year,
            venue=str(venue).strip(),
            url=msg.get("URL") or f"https://doi.org/{resolved_doi}",
            http_status=status,
            latency_ms=ms,
        )

    def query_openalex_doi(self, doi: str) -> ResolvedWork:
        t0 = time.perf_counter()
        url = (
            f"{OPENALEX_API_BASE}/https://doi.org/{urllib.parse.quote(doi, safe='')}"
            f"?mailto={urllib.parse.quote(self.contact_email, safe='')}"
        )
        status, payload, err = self.fetcher(url, {"Accept": "application/json", "User-Agent": self._headers["User-Agent"]}, self.timeout_sec)
        ms = int((time.perf_counter() - t0) * 1000)
        if status != 200 or not isinstance(payload, dict) or not payload.get("id"):
            return ResolvedWork(found=False, source="openalex", http_status=status, error=err, latency_ms=ms)

        authors = []
        for auth in (payload.get("authorships") or [])[:8]:
            dn = ((auth.get("author") or {}).get("display_name") or "").strip()
            if dn:
                authors.append(dn)
        raw_doi = str(payload.get("doi") or doi)
        norm_doi = raw_doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
        venue = (((payload.get("primary_location") or {}).get("source") or {}).get("display_name") or "").strip()
        return ResolvedWork(
            found=True,
            source="openalex",
            doi=norm_doi,
            title=str(payload.get("display_name") or payload.get("title") or "").strip(),
            authors=authors,
            year=payload.get("publication_year"),
            venue=venue,
            url=payload.get("doi") or payload.get("id"),
            http_status=status,
            latency_ms=ms,
        )

    @staticmethod
    def _candidate_rank_score(
        title_sim: float,
        authors: List[str],
        year: Optional[int],
        claimed_authors: Optional[List[str]] = None,
        claimed_year: Optional[int] = None,
    ) -> float:
        score = title_sim
        if claimed_authors and authors:
            blob = " ".join(authors).lower()
            meaningful = [t for t in claimed_authors if len(t) >= 4]
            if meaningful and any(tok in blob for tok in meaningful):
                score += 0.35
        if claimed_year and year:
            if abs(claimed_year - year) <= 1:
                score += 0.20
        return score

    def search_crossref_title(
        self,
        query: str,
        claimed_authors: Optional[List[str]] = None,
        claimed_year: Optional[int] = None,
        bibliographic_query: Optional[str] = None,
    ) -> ResolvedWork:
        t0 = time.perf_counter()
        q_str = bibliographic_query or query
        url = f"{CROSSREF_API_BASE}?query.bibliographic={urllib.parse.quote(q_str)}&rows=5"
        status, payload, err = self.fetcher(url, self._headers, self.timeout_sec)
        ms = int((time.perf_counter() - t0) * 1000)
        items = (((payload or {}).get("message") or {}).get("items") or []) if isinstance(payload, dict) else []
        if status != 200 or not items:
            return ResolvedWork(found=False, source="crossref", similarity=0.0, http_status=status, error=err, latency_ms=ms)

        best_tuple = None
        best_rank = -1.0
        for item in items:
            raw_title = item.get("title")
            title = str(raw_title[0] if isinstance(raw_title, list) and raw_title else (raw_title or "")).strip()
            authors = [
                " ".join(p for p in [a.get("given"), a.get("family")] if p).strip()
                for a in (item.get("author") or [])[:8]
                if a.get("given") or a.get("family")
            ]
            year = None
            parts = ((item.get("issued") or {}).get("date-parts") or [[]])[0]
            if parts and isinstance(parts[0], int):
                year = parts[0]
            sim = jaccard_similarity(query, title)
            rank = self._candidate_rank_score(sim, authors, year, claimed_authors, claimed_year)
            if rank > best_rank:
                best_rank = rank
                best_tuple = (item, title, authors, year, sim)

        item, title, authors, year, best_sim = best_tuple
        raw_venue = item.get("container-title")
        venue = raw_venue[0] if isinstance(raw_venue, list) and raw_venue else (raw_venue or "")
        doi = item.get("DOI")
        return ResolvedWork(
            found=True,
            source="crossref",
            doi=doi,
            title=title,
            authors=authors,
            year=year,
            venue=str(venue).strip(),
            url=item.get("URL") or (f"https://doi.org/{doi}" if doi else None),
            similarity=round(best_sim, 3),
            http_status=status,
            latency_ms=ms,
        )

    def search_openalex_title(
        self,
        query: str,
        claimed_authors: Optional[List[str]] = None,
        claimed_year: Optional[int] = None,
    ) -> ResolvedWork:
        t0 = time.perf_counter()
        url = (
            f"{OPENALEX_API_BASE}?search={urllib.parse.quote(query)}&per-page=5"
            f"&mailto={urllib.parse.quote(self.contact_email, safe='')}"
        )
        status, payload, err = self.fetcher(url, {"Accept": "application/json", "User-Agent": self._headers["User-Agent"]}, self.timeout_sec)
        ms = int((time.perf_counter() - t0) * 1000)
        results = (payload or {}).get("results") or [] if isinstance(payload, dict) else []
        if status != 200 or not results:
            return ResolvedWork(found=False, source="openalex", similarity=0.0, http_status=status, error=err, latency_ms=ms)

        best_tuple = None
        best_rank = -1.0
        for w in results:
            title = str(w.get("display_name") or w.get("title") or "").strip()
            authors = [
                ((a.get("author") or {}).get("display_name") or "").strip()
                for a in (w.get("authorships") or [])[:8]
                if (a.get("author") or {}).get("display_name")
            ]
            year = w.get("publication_year")
            sim = jaccard_similarity(query, title)
            rank = self._candidate_rank_score(sim, authors, year, claimed_authors, claimed_year)
            if rank > best_rank:
                best_rank = rank
                best_tuple = (w, title, authors, year, sim)

        w, title, authors, year, best_sim = best_tuple
        raw_doi = str(w.get("doi") or "")
        norm_doi = raw_doi.replace("https://doi.org/", "").replace("http://doi.org/", "") or None
        venue = (((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "").strip()
        return ResolvedWork(
            found=True,
            source="openalex",
            doi=norm_doi,
            title=title,
            authors=authors,
            year=year,
            venue=venue,
            url=w.get("doi") or w.get("id"),
            similarity=round(best_sim, 3),
            http_status=status,
            latency_ms=ms,
        )
