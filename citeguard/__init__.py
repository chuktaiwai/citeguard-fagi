"""CiteGuard-FAGI: Durable, evaluation-guarded academic citation verification agent.

Built for Future AGI Hacks (Problem 05: Research and knowledge work, Track 01: Best agent for a real job).
Wraps live Crossref and OpenAlex verification with deterministic hallucination guardrails,
durable SQLite checkpoint/resume execution, and Future AGI tracing + evals integration
(fi-instrumentation-otel + ai-evaluation + agent-learning-kit with offline/local fallback).
"""

__version__ = "0.1.0"
