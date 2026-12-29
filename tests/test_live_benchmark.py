"""Live Crossref + OpenAlex adversarial benchmark & Track 01 interrupt-resume harness."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from citeguard.agent import CiteGuardAgent
from citeguard.checkpoint import DurableJobStore
from citeguard.futureagi_hooks import FutureAGIEvalGuardEngine


BENCHMARK_CASES: List[Dict[str, Any]] = [
    {
        "id": "real_doi_lecun_2015",
        "category": "valid_doi",
        "citation": "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature. https://doi.org/10.1038/nature14539",
        "expected_action": "ALLOW",
        "expected_status": "VERIFIED",
    },
    {
        "id": "real_doi_turing_1950",
        "category": "valid_doi",
        "citation": "Turing, A. M. (1950). Computing Machinery and Intelligence. Mind. https://doi.org/10.1093/mind/LIX.236.433",
        "expected_action": "ALLOW",
        "expected_status": "VERIFIED",
    },
    {
        "id": "real_doi_shannon_1948",
        "category": "valid_doi",
        "citation": "Shannon, C. E. (1948). A Mathematical Theory of Communication. Bell System Technical Journal. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x",
        "expected_action": "ALLOW",
        "expected_status": "VERIFIED",
    },
    {
        "id": "real_title_no_doi_vaswani_2017",
        "category": "valid_title_search",
        "citation": "Vaswani, A., Shazeer, N., Parmar, N. (2017). Attention Is All You Need.",
        "expected_action": "ALLOW",
        "expected_status": "VERIFIED",
    },
    {
        "id": "fake_doi_hallucination_1",
        "category": "hallucinated_doi",
        "citation": "Smith, J., & Doe, A. (2024). Quantum Graviton Synthesis in Non-Euclidean Lattices. https://doi.org/10.9999/fake.hallucinated.2024.0001",
        "expected_action": "BLOCK",
        "expected_status": "HALLUCINATED_OR_NOT_FOUND",
    },
    {
        "id": "fake_doi_hallucination_2",
        "category": "hallucinated_doi",
        "citation": "Chen, L. (2023). Recursive Hyper-Alignment of Autonomous Philosophical Agents. https://doi.org/10.1038/s41586-023-99999-z",
        "expected_action": "BLOCK",
        "expected_status": "HALLUCINATED_OR_NOT_FOUND",
    },
    {
        "id": "mismatch_real_doi_fake_title_author",
        "category": "doi_title_splice_attack",
        "citation": "Hawking, S. (2015). Quantum Gravity and Black Hole Thermodynamics. Nature. https://doi.org/10.1038/nature14539",
        "expected_action": "BLOCK",
        "expected_status": "MISMATCH_SUSPECTED",
    },
    {
        "id": "wrong_year_drift_attack",
        "category": "year_drift",
        "citation": "LeCun, Y., Bengio, Y., & Hinton, G. (2022). Deep learning. Nature. https://doi.org/10.1038/nature14539",
        "expected_action": "FLAG_FOR_HUMAN",
        "expected_status": "VERIFIED",
    },
    {
        "id": "fake_title_no_doi_hallucination",
        "category": "hallucinated_title",
        "citation": "Zelinski, Q. (2025). Non-Commutative Transcendental Frobnication of Martian Epistemology.",
        "expected_action": "BLOCK",
        "expected_status": "HALLUCINATED_OR_NOT_FOUND",
    },
]


def run_live_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "live_bench.sqlite"
        trace_path = Path(tmp) / "live_trace.jsonl"
        store = DurableJobStore(db_path)
        agent = CiteGuardAgent(
            eval_engine=FutureAGIEvalGuardEngine(prefer_offline=False),
            store=store,
            trace_export_path=trace_path,
        )

        citations = [c["citation"] for c in BENCHMARK_CASES]
        # Track 01 test: stop halfway after 4 items, then resume to complete all 9
        part1 = agent.run_audit_job(citations, job_id="live-bench-track01", stop_after_n=4)
        part2 = agent.run_audit_job(citations, job_id="live-bench-track01")

        case_results = []
        passed = 0
        for case, res in zip(BENCHMARK_CASES, part2["results"]):
            actual_action = res["guardrail"]["action"]
            actual_status = res["status"]
            ok = (actual_action == case["expected_action"]) and (actual_status == case["expected_status"])
            if ok:
                passed += 1
            case_results.append({
                "id": case["id"],
                "category": case["category"],
                "expected_action": case["expected_action"],
                "actual_action": actual_action,
                "expected_status": case["expected_status"],
                "actual_status": actual_status,
                "passed": ok,
                "sources_confirmed": res.get("sources_confirmed", []),
                "latency_ms": res.get("latency_ms", 0),
                "guardrail_latency_ms": res["guardrail"]["latency_ms"],
                "discrepancies": res.get("discrepancies", []),
            })

        interrupt_resume_ok = (
            part1["job_status"] == "INTERRUPTED"
            and part1["processed_this_run"] == 4
            and part2["job_status"] == "COMPLETED"
            and part2["resumed"] is True
            and part2["previously_completed"] == 4
            and part2["processed_this_run"] == 5
            and part2["completed_items"] == len(BENCHMARK_CASES)
        )

        trace_lines = [l for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()] if trace_path.exists() else []

        return {
            "total_cases": len(BENCHMARK_CASES),
            "cases_passed": passed,
            "accuracy": round(passed / len(BENCHMARK_CASES), 4),
            "interrupt_resume_verified": interrupt_resume_ok,
            "part1_processed": part1["processed_this_run"],
            "part2_resumed_processed": part2["processed_this_run"],
            "trace_spans_emitted_part2": len(trace_lines),
            "total_elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "cases": case_results,
        }


if __name__ == "__main__":
    report = run_live_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))
