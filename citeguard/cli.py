"""CLI entry point for CiteGuard-FAGI.

Examples:
    python -m citeguard.cli verify "10.1038/nature14539"
    python -m citeguard.cli audit --file examples/sample_citations.txt --job-id demo1 --db state/jobs.db
    python -m citeguard.cli audit --file examples/sample_citations.txt --job-id demo1 --db state/jobs.db --stop-after 2
    python -m citeguard.cli audit --file examples/sample_citations.txt --job-id demo1 --db state/jobs.db
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import CiteGuardAgent
from .checkpoint import DurableJobStore
from .futureagi_hooks import FutureAGIEvalGuardEngine
from .parser import extract_citations_from_text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="citeguard", description="CiteGuard-FAGI: Durable evaluation-guarded citation verification agent")
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("verify", help="Verify a single citation or DOI live")
    v.add_argument("citation", help="Citation string or DOI to verify")
    v.add_argument("--offline-eval", action="store_true", help="Force local deterministic Future AGI eval/guardrail mode")
    v.add_argument("--trace-out", type=str, default=None, help="Optional JSONL path to export trace spans")

    a = sub.add_parser("audit", help="Run or resume a durable batch citation verification job")
    a.add_argument("--file", required=True, help="Path to text file containing citations (one per line)")
    a.add_argument("--job-id", default=None, help="Stable job ID for checkpoint/resume")
    a.add_argument("--db", default="state/citeguard_jobs.sqlite", help="SQLite checkpoint database path")
    a.add_argument("--stop-after", type=int, default=None, help="Simulate mid-run interruption after N items (Track 01 test)")
    a.add_argument("--trace-out", default="state/last_trace.jsonl", help="JSONL file to write OpenTelemetry-shaped trace spans")
    a.add_argument("--offline-eval", action="store_true", help="Force local deterministic Future AGI eval/guardrail mode")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eval_engine = FutureAGIEvalGuardEngine(prefer_offline=args.offline_eval)

    if args.command == "verify":
        agent = CiteGuardAgent(
            eval_engine=eval_engine,
            trace_export_path=Path(args.trace_out) if args.trace_out else None,
        )
        res = agent.verify_citation(args.citation)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["guardrail"]["action"] == "ALLOW" else 2

    if args.command == "audit":
        src = Path(args.file)
        if not src.exists():
            print(json.dumps({"error": f"File not found: {src}"}), file=sys.stderr)
            return 1
        citations = extract_citations_from_text(src.read_text(encoding="utf-8"))
        store = DurableJobStore(Path(args.db))
        agent = CiteGuardAgent(
            eval_engine=eval_engine,
            store=store,
            trace_export_path=Path(args.trace_out) if args.trace_out else None,
        )
        report = agent.run_audit_job(
            citations=citations,
            job_id=args.job_id,
            stop_after_n=args.stop_after,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
