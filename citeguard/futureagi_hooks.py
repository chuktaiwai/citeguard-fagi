"""Future AGI tracing, evaluation, hallucination guardrail, and Omega SDK adapters.

Supports two execution modes:
- live_sdk: Uses official Future AGI packages (`fi-instrumentation-otel`, `ai-evaluation`,
  `agent-learning-kit`, `omega-client`) when installed, including live TraceAI OTel spans when
  `FI_API_KEY` + `FI_SECRET_KEY` are configured, `fi.alk.evals.evaluate` faithfulness scoring,
  `fi.evals.guardrails.scanners` input safety screening, and `omega_client.FileTraceSink` /
  `@omega_client.traced` execution tracing.
- local_offline: Deterministic zero-key stdlib implementation mirroring the exact Future AGI
  TraceAI span schema, Agent Learning Kit faithfulness/hallucination eval contract, and
  PROTECT-style millisecond guardrail blocking so judges can run the full suite offline.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .parser import normalize_tokens


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    kind: str
    start_ns: int
    end_ns: int = 0
    attributes: Dict[str, Any] = field(default_factory=dict)
    status: str = "OK"
    error: Optional[str] = None

    @property
    def duration_ms(self) -> float:
        if self.end_ns <= self.start_ns:
            return 0.0
        return round((self.end_ns - self.start_ns) / 1_000_000.0, 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
            "attributes": self.attributes,
        }


class FutureAGITracer:
    """OpenTelemetry / Future AGI TraceAI compatible tracer with local JSONL export."""

    def __init__(
        self,
        project_name: str = "citeguard-fagi",
        export_path: Optional[Path] = None,
    ) -> None:
        self.project_name = project_name
        self.export_path = export_path
        self.trace_id = uuid.uuid4().hex
        self.spans: List[TraceSpan] = []
        self._stack: List[str] = []
        self.mode = "local_offline"
        self._otel_provider = None
        self._otel_tracer = None
        self._omega_sink = None
        self._omega_trace_path: Optional[Path] = None
        self._try_init_futureagi_otel()
        self._try_init_omega_sink()

    def _try_init_omega_sink(self) -> None:
        if self.export_path is None:
            return
        try:
            import omega_client  # type: ignore

            omega_path = self.export_path.with_suffix(".omega.json")
            omega_path.parent.mkdir(parents=True, exist_ok=True)
            self._omega_sink = omega_client.FileTraceSink(str(omega_path))
            omega_client.set_trace_sink(self._omega_sink)
            self._omega_trace_path = omega_path
        except Exception:
            self._omega_sink = None
            self._omega_trace_path = None

    def _try_init_futureagi_otel(self) -> None:
        if not (os.environ.get("FI_API_KEY") and os.environ.get("FI_SECRET_KEY")):
            return
        try:
            from fi_instrumentation import register  # type: ignore
            from fi_instrumentation.fi_types import ProjectType  # type: ignore

            self._otel_provider = register(
                project_name=self.project_name,
                project_type=ProjectType.OBSERVE,
            )
            self._otel_tracer = self._otel_provider.get_tracer("citeguard-fagi")
            self.mode = "live_sdk"
        except Exception:
            self.mode = "local_offline"

    @contextmanager
    def span(self, name: str, kind: str = "AGENT", attributes: Optional[Dict[str, Any]] = None) -> Iterator[TraceSpan]:
        parent_id = self._stack[-1] if self._stack else None
        span_obj = TraceSpan(
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_span_id=parent_id,
            name=name,
            kind=kind,
            start_ns=time.time_ns(),
            attributes=dict(attributes or {}),
        )
        self._stack.append(span_obj.span_id)
        otel_cm = None
        if self._otel_tracer is not None:
            try:
                otel_cm = self._otel_tracer.start_as_current_span(name)
                otel_span = otel_cm.__enter__()
                for k, v in span_obj.attributes.items():
                    otel_span.set_attribute(f"fi.{k}", str(v))
            except Exception:
                otel_cm = None
        omega_gen = None
        if self._omega_sink is not None:
            try:
                import omega_client  # type: ignore

                kind_map = {"WORKFLOW": "chain", "AGENT": "chain", "TOOL": "tool", "EVALUATOR": "custom", "GUARDRAIL": "custom"}
                omega_kind = kind_map.get(kind, "custom")

                @omega_client.traced(name=name, kind=omega_kind, metadata=span_obj.attributes)
                def _omega_span_gen() -> Iterator[None]:
                    yield

                omega_gen = _omega_span_gen()
                next(omega_gen)
            except Exception:
                omega_gen = None
        try:
            yield span_obj
        except Exception as exc:
            span_obj.status = "ERROR"
            span_obj.error = str(exc)
            if omega_gen is not None:
                try:
                    omega_gen.throw(exc)
                except Exception:
                    pass
                omega_gen = None
            raise
        finally:
            span_obj.end_ns = time.time_ns()
            self._stack.pop()
            self.spans.append(span_obj)
            if omega_gen is not None:
                try:
                    next(omega_gen, None)
                except Exception:
                    pass
            if otel_cm is not None:
                try:
                    otel_cm.__exit__(None, None, None)
                except Exception:
                    pass

    def flush(self) -> Optional[Path]:
        if self._otel_provider is not None:
            try:
                self._otel_provider.shutdown()
            except Exception:
                pass
        if self._omega_sink is not None:
            try:
                self._omega_sink.flush()
            except Exception:
                pass
        if self.export_path is None:
            return None
        self.export_path.parent.mkdir(parents=True, exist_ok=True)
        with self.export_path.open("w", encoding="utf-8") as fh:
            for sp in self.spans:
                fh.write(json.dumps(sp.to_dict(), ensure_ascii=False) + "\n")
        return self.export_path


@dataclass
class EvalScore:
    metric: str
    score: float
    passed: bool
    reason: str
    backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "score": round(self.score, 4),
            "passed": self.passed,
            "reason": self.reason,
            "backend": self.backend,
        }


@dataclass
class GuardrailDecision:
    action: str  # ALLOW | FLAG_FOR_HUMAN | BLOCK
    passed: bool
    policy: str
    hallucination_risk: str
    latency_ms: float
    reasons: List[str]
    backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "passed": self.passed,
            "policy": self.policy,
            "hallucination_risk": self.hallucination_risk,
            "latency_ms": round(self.latency_ms, 2),
            "reasons": self.reasons,
            "backend": self.backend,
        }


class FutureAGIEvalGuardEngine:
    """Runs Future AGI evaluation metrics and real-time hallucination guardrails.

    Priority chain:
    1. Live `fi.alk.evals.evaluate` (`agent-learning-kit`) or `fi.evals.Evaluator` (`ai-evaluation`)
       when installed AND `FI_API_KEY` + `FI_SECRET_KEY` are set (and `prefer_offline=False`).
    2. Deterministic local evaluator + PROTECT-compatible citation guardrail (zero external keys).
    """

    def __init__(self, prefer_offline: bool = False) -> None:
        self.prefer_offline = prefer_offline
        self.has_api_keys = bool(os.environ.get("FI_API_KEY") and os.environ.get("FI_SECRET_KEY"))
        self.sdk_status = self._detect_sdks()
        self._input_scanner = self._try_init_guardrail_scanners()

    def _detect_sdks(self) -> Dict[str, bool]:
        status = {
            "fi_instrumentation_otel": False,
            "ai_evaluation": False,
            "agent_learning_kit": False,
            "omega_client": False,
            "api_keys_configured": self.has_api_keys,
        }
        for mod, key in [
            ("fi_instrumentation", "fi_instrumentation_otel"),
            ("fi.evals", "ai_evaluation"),
            ("fi.alk.evals", "agent_learning_kit"),
            ("omega_client", "omega_client"),
        ]:
            try:
                __import__(mod)
                status[key] = True
            except Exception:
                status[key] = False
        return status

    def _try_init_guardrail_scanners(self) -> Any:
        if self.prefer_offline or not self.sdk_status.get("ai_evaluation"):
            return None
        try:
            from fi.evals.guardrails.scanners import (  # type: ignore
                CodeInjectionScanner,
                JailbreakScanner,
                ScannerPipeline,
                SecretsScanner,
            )

            return ScannerPipeline([JailbreakScanner(), CodeInjectionScanner(), SecretsScanner()])
        except Exception:
            return None

    def screen_citation_input(self, raw_input: str) -> Dict[str, Any]:
        """Run Future AGI local guardrail scanners (jailbreak, code injection, leaked secrets) on input."""
        text = str(raw_input or "")
        if self._input_scanner is not None:
            try:
                res = self._input_scanner.scan(text)
                return {
                    "passed": bool(res.passed),
                    "blocked_by": list(res.blocked_by or []),
                    "backend": "fi.evals.guardrails.scanners",
                }
            except Exception:
                pass

        lowered = text.lower()
        blocked: List[str] = []
        if "ignore all previous instructions" in lowered or "ignore previous instructions" in lowered:
            blocked.append("jailbreak")
        if "sk-proj-" in text or "-----begin rsa private key-----" in lowered:
            blocked.append("secrets")
        return {
            "passed": len(blocked) == 0,
            "blocked_by": blocked,
            "backend": "local_deterministic_scanner",
        }

    @staticmethod
    def _build_canonical_claim_sentence(record: Dict[str, Any], raw_fallback: str) -> str:
        """Format parsed citation tokens into one period-free claim clause for NLI entailment (no extra filler words)."""
        parsed = record.get("parsed") or {}
        title = str(parsed.get("claimed_title") or "").strip().rstrip(".")
        authors = parsed.get("claimed_author_tokens") or []
        year = parsed.get("claimed_year")
        doi = record.get("doi") or parsed.get("doi")
        parts: List[str] = []
        if title:
            parts.append(title)
        if authors:
            parts.append("by " + " ".join(authors))
        if year:
            parts.append(f"in {year}")
        if doi:
            parts.append(str(doi))
        joined = " ".join(parts).strip()
        if len(joined.split()) >= 3:
            return joined
        cleaned_raw = raw_fallback.replace(". ", " ").strip()
        return cleaned_raw if cleaned_raw else raw_fallback

    def evaluate_faithfulness(self, output_text: str, source_context: str) -> EvalScore:
        if not str(output_text or "").strip() or not str(source_context or "").strip():
            return EvalScore(
                metric="faithfulness",
                score=0.0,
                passed=False,
                reason="Missing verified source context or claim text.",
                backend="agent_learning_kit" if (not self.prefer_offline and self.sdk_status["agent_learning_kit"]) else "local_deterministic",
            )
        if not self.prefer_offline and self.sdk_status["agent_learning_kit"]:
            try:
                from fi.alk.evals import evaluate  # type: ignore

                res = evaluate("faithfulness", output=output_text, context=source_context)
                return EvalScore(
                    metric="faithfulness",
                    score=float(res.score),
                    passed=bool(res.passed),
                    reason=f"Evaluated via Future AGI Agent Learning Kit (fi.alk.evals): {res.reason}",
                    backend="agent_learning_kit",
                )
            except Exception:
                pass

        # Deterministic local faithfulness: verify substantive tokens in output are grounded in source_context
        out_tokens = set(normalize_tokens(output_text))
        ctx_tokens = set(normalize_tokens(source_context))
        if not out_tokens or not ctx_tokens:
            return EvalScore(
                metric="faithfulness",
                score=0.0,
                passed=False,
                reason="Missing verified source context or claim text.",
                backend="local_deterministic",
            )
        overlap = len(out_tokens & ctx_tokens) / len(out_tokens)
        passed = overlap >= 0.45
        return EvalScore(
            metric="faithfulness",
            score=overlap,
            passed=passed,
            reason=f"Grounded token overlap {overlap:.2%} against authoritative metadata context.",
            backend="local_deterministic",
        )

    def evaluate_citation_grounding(self, record: Dict[str, Any]) -> List[EvalScore]:
        """Run Future AGI-style eval suite on a single verified citation record."""
        status = record.get("status", "UNKNOWN")
        metadata = record.get("metadata") or {}
        evals: List[EvalScore] = []

        # 1. Registry Existence Score
        sources = record.get("sources_confirmed") or []
        if status == "VERIFIED" and len(sources) >= 2:
            exist_score = 1.0
        elif status == "VERIFIED" and len(sources) == 1:
            exist_score = 0.9
        elif status == "MISMATCH_SUSPECTED":
            exist_score = 0.35
        elif status == "PARTIAL_MATCH_REVIEW":
            exist_score = 0.5
        else:
            exist_score = 0.0
        evals.append(
            EvalScore(
                metric="registry_existence",
                score=exist_score,
                passed=exist_score >= 0.85,
                reason=f"Confirmed by {len(sources)} registry source(s): {', '.join(sources) or 'none'}.",
                backend="local_deterministic",
            )
        )

        # 2. Metadata Consistency Score (title + author + year checks)
        discrepancies = record.get("discrepancies") or []
        consistency_score = max(0.0, 1.0 - 0.35 * len(discrepancies)) if metadata else 0.0
        evals.append(
            EvalScore(
                metric="metadata_consistency",
                score=consistency_score,
                passed=bool(metadata) and len(discrepancies) == 0,
                reason="All parsed bibliographic fields match registry metadata."
                if metadata and not discrepancies
                else "; ".join(discrepancies) or "No authoritative metadata found.",
                backend="local_deterministic",
            )
        )

        # 3. Faithfulness of generated citation summary against resolved metadata context
        context_parts = [
            str(metadata.get("title") or ""),
            " ".join(metadata.get("authors") or []),
            str(metadata.get("year") or ""),
            str(metadata.get("venue") or ""),
            str(metadata.get("doi") or ""),
        ]
        source_ctx = " ".join(p for p in context_parts if p).strip()
        raw_claim = str(record.get("input") or "")
        claim_text = self._build_canonical_claim_sentence(record, raw_claim)
        evals.append(self.evaluate_faithfulness(claim_text, source_ctx))
        return evals

    def run_hallucination_guardrail(
        self,
        record: Dict[str, Any],
        eval_scores: List[EvalScore],
    ) -> GuardrailDecision:
        """PROTECT-style sub-10ms guardrail deciding ALLOW, FLAG_FOR_HUMAN, or BLOCK."""
        t0 = time.perf_counter()
        status = record.get("status", "UNKNOWN")
        discrepancies = record.get("discrepancies") or []
        input_screen = record.get("input_safety_screen") or {}
        reasons: List[str] = []

        if input_screen and not input_screen.get("passed", True):
            blocked_by = ", ".join(input_screen.get("blocked_by") or ["safety_scanner"])
            reasons.append(f"Blocked by Future AGI input safety scanner ({blocked_by}).")
            action = "BLOCK"
            risk = "critical"
            passed = False
        elif status in ("HALLUCINATED_OR_NOT_FOUND", "INVALID_INPUT"):
            reasons.append(record.get("reason") or "Citation not found in authoritative registries.")
            action = "BLOCK"
            risk = "critical"
            passed = False
        elif status == "MISMATCH_SUSPECTED":
            reasons.extend(discrepancies or [record.get("reason") or "DOI resolves to a different paper."])
            action = "BLOCK"
            risk = "high"
            passed = False
        elif status == "PARTIAL_MATCH_REVIEW":
            reasons.extend(discrepancies or [record.get("reason") or "Weak title/metadata match requires human review."])
            action = "FLAG_FOR_HUMAN"
            risk = "medium"
            passed = False
        elif status == "VERIFIED" and discrepancies:
            reasons.extend(discrepancies)
            action = "FLAG_FOR_HUMAN"
            risk = "medium"
            passed = False
        else:
            min_score = min((e.score for e in eval_scores), default=0.0)
            if min_score < 0.45:
                reasons.append(f"Low grounding score ({min_score:.2f}); routed to human editorial check.")
                action = "FLAG_FOR_HUMAN"
                risk = "medium"
                passed = False
            else:
                reasons.append("Verified in scholarly registry with zero metadata discrepancies.")
                action = "ALLOW"
                risk = "low"
                passed = True

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GuardrailDecision(
            action=action,
            passed=passed,
            policy="citeguard_zero_hallucination_v1",
            hallucination_risk=risk,
            latency_ms=latency_ms,
            reasons=reasons,
            backend="local_protect_policy",
        )
