"""Core CiteGuard-FAGI durable multi-step citation verification agent."""

from __future__ import annotations

import hashlib
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .checkpoint import DurableJobStore
from .futureagi_hooks import FutureAGIEvalGuardEngine, FutureAGITracer
from .parser import ParsedCitation, jaccard_similarity, parse_citation, title_containment
from .resolver import AcademicMetadataResolver, ResolvedWork


def _check_metadata_discrepancies(parsed: ParsedCitation, resolved: ResolvedWork) -> List[str]:
    discrepancies: List[str] = []

    # 1. Title mismatch check (when a substantial claimed title is present)
    if parsed.claimed_title and resolved.title:
        sim = jaccard_similarity(parsed.claimed_title, resolved.title)
        cont = title_containment(parsed.claimed_title, resolved.title)
        if sim < 0.25 and cont < 0.50:
            discrepancies.append(
                f"Title mismatch: claimed '{parsed.claimed_title[:80]}' vs registry '{resolved.title[:80]}' (jaccard={sim:.2f})."
            )

    # 2. Year drift check (>1 year difference catches fabricated/wrong-edition years)
    if parsed.claimed_year and resolved.year:
        if abs(parsed.claimed_year - resolved.year) > 1:
            discrepancies.append(
                f"Year mismatch: claimed {parsed.claimed_year} vs registry {resolved.year}."
            )

    # 3. Author surname mismatch check (only if both claimed and resolved authors exist)
    if parsed.claimed_author_tokens and resolved.authors:
        resolved_author_blob = " ".join(resolved.authors).lower()
        # Require at least one claimed author token (len >= 4) to appear in resolved authors
        meaningful_claimed = [t for t in parsed.claimed_author_tokens if len(t) >= 4]
        if meaningful_claimed:
            if not any(tok in resolved_author_blob for tok in meaningful_claimed):
                # Avoid false alarms when the citation string had no author prefix (i.e. raw title only)
                # Check if claimed_author_tokens is largely overlapping with the title itself
                title_blob = resolved.title.lower()
                if not any(tok in title_blob for tok in meaningful_claimed):
                    discrepancies.append(
                        f"Author mismatch: claimed tokens {meaningful_claimed[:3]} not found in registry authors {resolved.authors[:3]}."
                    )

    return discrepancies


class CiteGuardAgent:
    """Evaluation-guarded, interrupt-resumable academic citation verification agent."""

    def __init__(
        self,
        resolver: Optional[AcademicMetadataResolver] = None,
        eval_engine: Optional[FutureAGIEvalGuardEngine] = None,
        store: Optional[DurableJobStore] = None,
        trace_export_path: Optional[Path] = None,
        project_name: str = "citeguard-fagi",
    ) -> None:
        self.resolver = resolver or AcademicMetadataResolver()
        self.eval_engine = eval_engine or FutureAGIEvalGuardEngine()
        self.store = store
        self.trace_export_path = trace_export_path
        self.project_name = project_name

    def as_omega_tool(self, omega_client_instance: Any, *, entry: Optional[str] = None, thread_id: Optional[str] = None) -> Any:
        """Expose CiteGuard-FAGI as an Omega remote tool via `omega_client.as_tool` for Track 01 multi-agent teams."""
        import omega_client  # type: ignore

        return omega_client.as_tool(
            omega_client_instance,
            name="citeguard_verify_citation",
            description="Verify an academic citation against Crossref and OpenAlex with Future AGI hallucination guardrails.",
            entry=entry,
            thread_id=thread_id,
            input_schema={
                "type": "object",
                "properties": {"citation": {"type": "string", "description": "Raw academic citation or DOI"}},
                "required": ["citation"],
            },
        )

    def verify_citation(self, raw_input: str, tracer: Optional[FutureAGITracer] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        owns_tracer = tracer is None
        active_tracer = tracer or FutureAGITracer(project_name=self.project_name, export_path=self.trace_export_path)

        with active_tracer.span("verify_citation", kind="AGENT", attributes={"input_len": len(str(raw_input or ""))}):
            input_screen = self.eval_engine.screen_citation_input(raw_input)
            parsed = parse_citation(raw_input)
            parsed_dict = {
                "doi": parsed.doi,
                "claimed_title": parsed.claimed_title,
                "claimed_year": parsed.claimed_year,
                "claimed_author_tokens": parsed.claimed_author_tokens,
            }
            if not input_screen.get("passed", True):
                blocked_by = ", ".join(input_screen.get("blocked_by") or ["safety_scanner"])
                record = {
                    "input": parsed.raw,
                    "mode": "input_guardrail",
                    "doi": parsed.doi,
                    "parsed": parsed_dict,
                    "input_safety_screen": input_screen,
                    "status": "UNSAFE_INPUT",
                    "sources_confirmed": [],
                    "discrepancies": [f"Input rejected by Future AGI safety scanner ({blocked_by})."],
                    "metadata": None,
                    "reason": f"Input rejected by Future AGI safety scanner ({blocked_by}).",
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                }
            elif not parsed.raw:
                record: Dict[str, Any] = {
                    "input": "",
                    "mode": "none",
                    "doi": None,
                    "parsed": parsed_dict,
                    "input_safety_screen": input_screen,
                    "status": "INVALID_INPUT",
                    "sources_confirmed": [],
                    "discrepancies": ["Empty citation input."],
                    "metadata": None,
                    "reason": "Empty citation input.",
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                }
            elif parsed.doi:
                record = self._verify_via_doi(parsed, active_tracer, t0)
                record["parsed"] = parsed_dict
                record["input_safety_screen"] = input_screen
            else:
                record = self._verify_via_bibliographic_search(parsed, active_tracer, t0)
                record["parsed"] = parsed_dict
                record["input_safety_screen"] = input_screen

            with active_tracer.span("futureagi_eval_suite", kind="EVALUATOR", attributes={"status": record["status"]}):
                evals = self.eval_engine.evaluate_citation_grounding(record)
                record["evals"] = [e.to_dict() for e in evals]

            with active_tracer.span("futureagi_hallucination_guardrail", kind="GUARDRAIL", attributes={"status": record["status"]}):
                guard = self.eval_engine.run_hallucination_guardrail(record, evals)
                record["guardrail"] = guard.to_dict()
                record["hallucination_risk"] = guard.hallucination_risk

        if owns_tracer and self.trace_export_path is not None:
            trace_file = active_tracer.flush()
            record["trace_export"] = str(trace_file) if trace_file else None
            if active_tracer._omega_trace_path is not None:
                record["omega_trace_export"] = str(active_tracer._omega_trace_path)

        return record

    def _verify_via_doi(self, parsed: ParsedCitation, tracer: FutureAGITracer, t0: float) -> Dict[str, Any]:
        assert parsed.doi is not None
        with tracer.span("tool_crossref_doi", kind="TOOL", attributes={"doi": parsed.doi}):
            cr = self.resolver.query_crossref_doi(parsed.doi)
        with tracer.span("tool_openalex_doi", kind="TOOL", attributes={"doi": parsed.doi}):
            oa = self.resolver.query_openalex_doi(parsed.doi)

        best = cr if cr.found else (oa if oa.found else None)
        if best is None:
            return {
                "input": parsed.raw,
                "mode": "doi",
                "doi": parsed.doi,
                "status": "HALLUCINATED_OR_NOT_FOUND",
                "sources_confirmed": [],
                "discrepancies": [f"DOI '{parsed.doi}' does not exist in Crossref or OpenAlex."],
                "metadata": None,
                "reason": f"DOI '{parsed.doi}' was not found in Crossref or OpenAlex. High likelihood of an AI-hallucinated or invalid DOI.",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }

        # Merge authors/year/venue from secondary source if primary missed a field
        secondary = oa if best.source == "crossref" and oa.found else (cr if best.source == "openalex" and cr.found else None)
        merged_authors = best.authors or (secondary.authors if secondary else [])
        merged_year = best.year or (secondary.year if secondary else None)
        merged_venue = best.venue or (secondary.venue if secondary else "")
        merged_work = ResolvedWork(
            found=True,
            source=best.source,
            doi=best.doi,
            title=best.title,
            authors=merged_authors,
            year=merged_year,
            venue=merged_venue,
            url=best.url,
        )

        discrepancies = _check_metadata_discrepancies(parsed, merged_work)
        has_title_mismatch = any(d.startswith("Title mismatch:") for d in discrepancies)
        has_author_mismatch = any(d.startswith("Author mismatch:") for d in discrepancies)
        sources = [s for s, w in (("crossref", cr), ("openalex", oa)) if w.found]

        if has_title_mismatch or has_author_mismatch:
            status = "MISMATCH_SUSPECTED"
            reason = discrepancies[0]
        else:
            status = "VERIFIED"
            reason = f"Confirmed in {' and '.join(sources)}."
            if discrepancies:
                reason += f" Note: {discrepancies[0]}"

        return {
            "input": parsed.raw,
            "mode": "doi",
            "doi": merged_work.doi,
            "status": status,
            "sources_confirmed": sources,
            "discrepancies": discrepancies,
            "metadata": {
                "doi": merged_work.doi,
                "title": merged_work.title,
                "authors": merged_work.authors,
                "year": merged_work.year,
                "venue": merged_work.venue,
                "url": merged_work.url,
            },
            "reason": reason,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }

    def _verify_via_bibliographic_search(self, parsed: ParsedCitation, tracer: FutureAGITracer, t0: float) -> Dict[str, Any]:
        query = parsed.claimed_title or parsed.raw
        with tracer.span("tool_crossref_search", kind="TOOL", attributes={"query": query[:80]}):
            cr = self.resolver.search_crossref_title(
                query,
                claimed_authors=parsed.claimed_author_tokens,
                claimed_year=parsed.claimed_year,
                bibliographic_query=parsed.raw,
            )
        with tracer.span("tool_openalex_search", kind="TOOL", attributes={"query": query[:80]}):
            oa = self.resolver.search_openalex_title(
                query,
                claimed_authors=parsed.claimed_author_tokens,
                claimed_year=parsed.claimed_year,
            )

        candidates = [c for c in (cr, oa) if c.found]
        candidates.sort(
            key=lambda c: self.resolver._candidate_rank_score(
                c.similarity or 0.0,
                c.authors,
                c.year,
                parsed.claimed_author_tokens,
                parsed.claimed_year,
            ),
            reverse=True,
        )
        top = candidates[0] if candidates else None

        if top and (top.similarity or 0.0) >= 0.45:
            discrepancies = _check_metadata_discrepancies(parsed, top)
            sources = [c.source for c in candidates if (c.similarity or 0.0) >= 0.35]
            status = "MISMATCH_SUSPECTED" if any(d.startswith("Author mismatch:") for d in discrepancies) else "VERIFIED"
            return {
                "input": parsed.raw,
                "mode": "bibliographic_search",
                "doi": top.doi,
                "status": status,
                "similarity": top.similarity,
                "sources_confirmed": sources,
                "discrepancies": discrepancies,
                "metadata": {
                    "doi": top.doi,
                    "title": top.title,
                    "authors": top.authors,
                    "year": top.year,
                    "venue": top.venue,
                    "url": top.url,
                },
                "reason": discrepancies[0] if status == "MISMATCH_SUSPECTED" else f"Matched real work in {top.source} (similarity {(top.similarity or 0.0) * 100:.0f}%).",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }

        if top and (top.similarity or 0.0) >= 0.35:
            weak_disc = _check_metadata_discrepancies(parsed, top)
            # If both author and year fail on a weak title match, treat as hallucinated rather than partial match
            has_author_err = any(d.startswith("Author mismatch:") for d in weak_disc)
            has_year_err = any(d.startswith("Year mismatch:") for d in weak_disc)
            if not (has_author_err and has_year_err):
                return {
                    "input": parsed.raw,
                    "mode": "bibliographic_search",
                    "doi": top.doi,
                    "status": "PARTIAL_MATCH_REVIEW",
                    "similarity": top.similarity,
                    "sources_confirmed": [top.source],
                    "discrepancies": [f"Weak title overlap ({(top.similarity or 0.0) * 100:.0f}%); manual verification required."] + weak_disc,
                    "metadata": {
                        "doi": top.doi,
                        "title": top.title,
                        "authors": top.authors,
                        "year": top.year,
                        "venue": top.venue,
                        "url": top.url,
                    },
                    "reason": f"Only weak match found ({(top.similarity or 0.0) * 100:.0f}% overlap). Verify title, authors, and year manually.",
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                }

        return {
            "input": parsed.raw,
            "mode": "bibliographic_search",
            "doi": None,
            "status": "HALLUCINATED_OR_NOT_FOUND",
            "similarity": top.similarity if top else 0.0,
            "sources_confirmed": [],
            "discrepancies": ["No matching publication found in Crossref or OpenAlex."],
            "metadata": None,
            "reason": "No matching publication found in Crossref or OpenAlex. High likelihood of an AI-hallucinated citation.",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }

    def run_audit_job(
        self,
        citations: List[str],
        job_id: Optional[str] = None,
        stop_after_n: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run or resume a durable batch citation verification job (Track 01 interrupt-safe)."""
        if not job_id:
            digest = hashlib.sha256("\n".join(citations).encode("utf-8")).hexdigest()[:12]
            job_id = f"job-{digest}-{uuid.uuid4().hex[:6]}"

        tracer = FutureAGITracer(project_name=self.project_name, export_path=self.trace_export_path)
        t0 = time.perf_counter()

        with tracer.span("run_audit_job", kind="WORKFLOW", attributes={"job_id": job_id, "total": len(citations)}):
            resumed = False
            previously_completed = 0
            if self.store is not None:
                job_meta = self.store.create_or_resume_job(job_id, citations)
                resumed = bool(job_meta["resumed"])
                previously_completed = int(job_meta["completed_items"])
                pending = self.store.get_pending_items(job_id)
            else:
                pending = [{"item_index": i, "raw_input": c} for i, c in enumerate(citations)]

            processed_this_run = 0
            interrupted = False
            local_results: List[Dict[str, Any]] = []

            for item in pending:
                if stop_after_n is not None and processed_this_run >= stop_after_n:
                    interrupted = True
                    break
                res = self.verify_citation(item["raw_input"], tracer=tracer)
                res["item_index"] = item["item_index"]
                if self.store is not None:
                    self.store.save_item_result(job_id, item["item_index"], res)
                else:
                    local_results.append(res)
                processed_this_run += 1

            if self.store is not None:
                final_status = "INTERRUPTED" if interrupted else "COMPLETED"
                self.store.mark_job_status(job_id, final_status)
                all_results = self.store.load_all_results(job_id)
            else:
                final_status = "INTERRUPTED" if interrupted else "COMPLETED"
                all_results = local_results

        trace_file = tracer.flush()

        completed_results = [r for r in all_results if "guardrail" in r]
        allowed = sum(1 for r in completed_results if r["guardrail"]["action"] == "ALLOW")
        flagged = sum(1 for r in completed_results if r["guardrail"]["action"] == "FLAG_FOR_HUMAN")
        blocked = sum(1 for r in completed_results if r["guardrail"]["action"] == "BLOCK")

        return {
            "job_id": job_id,
            "job_status": final_status,
            "resumed": resumed,
            "previously_completed": previously_completed,
            "processed_this_run": processed_this_run,
            "total_items": len(citations),
            "completed_items": len(completed_results),
            "summary": {
                "allowed": allowed,
                "flagged_for_human": flagged,
                "blocked_hallucinations": blocked,
                "guardrail_block_rate": round(blocked / len(completed_results), 4) if completed_results else 0.0,
            },
            "futureagi": {
                "tracer_mode": tracer.mode,
                "span_count": len(tracer.spans),
                "trace_id": tracer.trace_id,
                "trace_export": str(trace_file) if trace_file else None,
                "omega_trace_export": str(tracer._omega_trace_path) if tracer._omega_trace_path else None,
                "sdk_detected": self.eval_engine.sdk_status,
            },
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "results": all_results,
        }
