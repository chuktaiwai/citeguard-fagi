# CiteGuard-FAGI

**Durable, evaluation-guarded academic citation verification agent** built for **Future AGI Hacks** (Problem 05: *Research and knowledge work* & Track 01: *Best agent for a real job* — live interrupt + resume).

CiteGuard-FAGI parses free-form bibliographies or manuscripts, verifies every citation live against authoritative scholarly registries (**Crossref** and **OpenAlex**), detects four distinct LLM hallucination failure modes, enforces a sub-millisecond **PROTECT-style guardrail policy** (`ALLOW` / `FLAG_FOR_HUMAN` / `BLOCK`), emits **Future AGI TraceAI** OpenTelemetry spans + evaluation metrics, and persists per-item progress in **SQLite** so an agent interrupted mid-run resumes cleanly without repeating completed work.

---

## Architecture

```mermaid
flowchart LR
    A["Input Citations / Manuscript"] --> B["Citation Parser\n(DOI, Title, Authors, Year)"]
    B --> C["DurableJobStore (SQLite)\nCheckpoints Every Completed Item"]
    C --> D["Live Scholarly Resolvers\nCrossref + OpenAlex HTTPS"]
    D --> E["Discrepancy Engine\nNonexistent DOI | Title/Author Splice | Year Drift | Fake Title"]
    E --> F["Future AGI Eval Suite\nregistry_existence | metadata_consistency | faithfulness"]
    F --> G["Hallucination Guardrail\nALLOW | FLAG_FOR_HUMAN | BLOCK (<1ms)"]
    G --> H["Future AGI TraceAI\nfi-instrumentation-otel OR Local JSONL Spans"]
    G --> C
```

```text
  [Citations] --> [Parser] --> [SQLite Checkpoint Loop (Interrupt / Resume Safe)]
                                       |
                      +----------------+----------------+
                      v                                 v
             [Crossref REST API]               [OpenAlex REST API]
                      +----------------+----------------+
                                       v
                         [4-Mode Discrepancy Detector]
                                       v
              [Future AGI Eval Suite: fi.alk.evals / Local Fallback]
                                       v
               [Hallucination Guardrail: ALLOW | FLAG | BLOCK]
                                       v
            [Future AGI TraceAI: fi-instrumentation-otel / JSONL]
```

### Four Hallucination Failure Modes Caught

| Failure Mode | Example Attack | Status | Guardrail Action |
| :--- | :--- | :--- | :--- |
| **Nonexistent DOI** | Fabricated DOI (`10.9999/fake...` or `10.1038/s41586-023-99999-z`) | `HALLUCINATED_OR_NOT_FOUND` | `BLOCK` |
| **DOI-to-Wrong-Paper Splice** | Real DOI (`10.1038/nature14539`) paired with Stephen Hawking + fake title | `MISMATCH_SUSPECTED` | `BLOCK` |
| **Publication Year Drift** | Real DOI + real authors/title, wrong year (`2022` instead of `2015`) | `VERIFIED` (with discrepancy) | `FLAG_FOR_HUMAN` |
| **Fabricated Title (No DOI)** | Invented title + invented author with no DOI | `HALLUCINATED_OR_NOT_FOUND` | `BLOCK` |

---

## One-Command Setup & Verification

Requires **Python 3.10+**. The core agent, SQLite durability engine, local trace/eval/guardrail fallback, unit tests, and live Crossref/OpenAlex benchmark require **zero third-party packages and zero API keys**.

```bash
git clone https://github.com/chuktaiwai/citeguard-fagi.git
cd citeguard-fagi

# Run everything in one command:
# (a) 13/13 offline unit tests
# (b) cross-process SQLite interrupt (exit 130) + fresh-process resume demo
# (c) 9/9 live Crossref + OpenAlex adversarial benchmark -> demo_output/demo_summary.{json,md}
python demo_runner.py
```

To run offline only (zero network access):

```bash
python demo_runner.py --offline-only
```

---

## Core Commands

### 1. Offline Deterministic Unit Tests (13/13)

```bash
python -m unittest discover -s tests -p "test_unit_*.py" -v
```

### 2. Live Crossref + OpenAlex Adversarial Benchmark (9/9 + Interrupt/Resume)

```bash
python tests/test_live_benchmark.py
```

Latest verified benchmark run (`9/9`, `100.0%` accuracy, `interrupt_resume_verified: true`, max guardrail latency `<= 0.05 ms`):
- 3 valid DOIs (`LeCun 2015`, `Turing 1950`, `Shannon 1948`) -> `ALLOW / VERIFIED`
- 1 valid title-only search (`Vaswani 2017`) -> `ALLOW / VERIFIED`
- 2 fabricated DOIs -> `BLOCK / HALLUCINATED_OR_NOT_FOUND`
- 1 real DOI spliced with fake author & title (`Hawking` + `10.1038/nature14539`) -> `BLOCK / MISMATCH_SUSPECTED`
- 1 year-drift citation (`LeCun 2022` vs `2015`) -> `FLAG_FOR_HUMAN / VERIFIED`
- 1 fabricated title without DOI -> `BLOCK / HALLUCINATED_OR_NOT_FOUND`

### 3. Single Citation Live Check

```bash
python citeguard_cli.py verify "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature. https://doi.org/10.1038/nature14539"
```

---

## Track 01 Live SQLite Interrupt & Resume Walkthrough

Track 01 judges test whether an agent stopped halfway through a task can finish the job without repeating completed steps or losing state.

```bash
# Step 1: Start a 5-citation batch audit and interrupt after 2 items
python citeguard_cli.py audit \
  --file examples/sample_citations.txt \
  --job-id judge-track01-demo \
  --db state/demo_jobs.sqlite \
  --trace-out state/demo_trace.jsonl \
  --stop-after 2

# Output shows:
#   "job_status": "INTERRUPTED",
#   "resumed": false,
#   "processed_this_run": 2,
#   "completed_items": 2,
#   "total_items": 5

# Step 2: Resume the exact same job-id in a fresh process (no --stop-after)
python citeguard_cli.py audit \
  --file examples/sample_citations.txt \
  --job-id judge-track01-demo \
  --db state/demo_jobs.sqlite \
  --trace-out state/demo_trace.jsonl

# Output shows:
#   "job_status": "COMPLETED",
#   "resumed": true,
#   "previously_completed": 2,
#   "processed_this_run": 3,
#   "completed_items": 5,
#   "total_items": 5
```

Every item result is committed atomically to SQLite (`jobs` + `job_items` tables) inside `citeguard/checkpoint.py`. Even if the process receives `SIGINT` or crashes unexpectedly, restarting with the same `--job-id` skips every `DONE` item and completes only the remaining `PENDING` citations.

---

## Future AGI Integration (TraceAI, Evals, Guardrails)

CiteGuard-FAGI operates cleanly in **both** modes with zero code changes:

1. **Dry-Run / Local Trace Mode (Default, Zero Keys Required):**
   - `FutureAGITracer` records full parent-child OpenTelemetry-shaped spans (`run_audit_job` -> `verify_citation` -> `tool_crossref_*` / `tool_openalex_*` -> `futureagi_eval_suite` -> `futureagi_hallucination_guardrail`) and exports them to JSONL.
   - `FutureAGIEvalGuardEngine` runs deterministic `registry_existence`, `metadata_consistency`, and `faithfulness` scoring plus sub-millisecond PROTECT-style guardrail enforcement (`ALLOW`, `FLAG_FOR_HUMAN`, `BLOCK`).
2. **Live Future AGI Cloud Mode (Automatic When Keys + SDKs Are Present):**
   Install the optional official Future AGI SDK packages and set your credentials from `https://app.futureagi.com` (Developer -> Keys, once Early Access is active):

```bash
pip install -r requirements-futureagi.txt
cp .env.example .env
export FI_API_KEY="your-future-agi-api-key"
export FI_SECRET_KEY="your-future-agi-secret-key"
export FI_BASE_URL="https://api.futureagi.com"
```

When the packages in `requirements-futureagi.txt` (`fi-instrumentation-otel`, `ai-evaluation`, `agent-learning-kit`, `omega-client`) are installed:
- `FutureAGITracer` automatically calls `fi_instrumentation.register(project_name="citeguard-fagi", project_type=ProjectType.OBSERVE)` when `FI_API_KEY` and `FI_SECRET_KEY` are set (`tracer_mode: "live_sdk"`), and simultaneously records nested `@omega_client.traced` execution events to `omega_client.FileTraceSink` (`.omega.json`) even without cloud keys.
- `FutureAGIEvalGuardEngine` automatically runs `fi.evals.guardrails.scanners.ScannerPipeline` (`JailbreakScanner`, `CodeInjectionScanner`, `SecretsScanner`) on incoming citations and routes faithfulness scoring through `fi.alk.evals.evaluate("faithfulness", output=..., context=...)` (`agent-learning-kit`), while retaining deterministic local fallback if offline or if `--offline-eval` is passed.
- `CiteGuardAgent.as_omega_tool(omega_client_instance)` exposes the citation verifier directly as an Omega remote tool (`omega_client.as_tool`) for Track 01 multi-agent deployments.

---

## Prior Work Disclosure (Pre-15 December)

In strict compliance with Future AGI Hacks fair-play rules (*"Tell us what you built before 15 December"*):

- **Pre-15 December Prior Work:** Our earlier open citation-checking microservice (`citecheck-x402`, a stateless Node.js HTTP service for basic DOI lookups) predated 15 December. The idea of querying Crossref and OpenAlex REST APIs and using token-Jaccard title overlap comes from that earlier project.
- **Newly Built for Future AGI Hacks (Post-15 December):** The entire `CiteGuard-FAGI` Python codebase in this repository was written from scratch for Future AGI Hacks, including:
  - Stateful durable citation verification agent (`citeguard/agent.py`)
  - SQLite per-item checkpoint & cross-process interrupt/resume engine (`citeguard/checkpoint.py`)
  - Multi-field bibliographic parser and 4-mode discrepancy detector covering title/author splicing and year drift (`citeguard/parser.py`, `citeguard/resolver.py`)
  - Future AGI TraceAI (`fi-instrumentation-otel`), Evals (`agent-learning-kit` / `ai-evaluation`), and sub-millisecond PROTECT-style hallucination guardrail adapter with local dry-run fallback (`citeguard/futureagi_hooks.py`)
  - 9-case live adversarial benchmark suite, 10-case offline unit suite, CLI, and deterministic end-to-end demo runner (`tests/`, `citeguard/cli.py`, `demo_runner.py`).

---

## Repository Structure

```text
citeguard-fagi/
├── citeguard/
│   ├── __init__.py
│   ├── agent.py              # Core verification workflow & durable batch runner
│   ├── checkpoint.py         # SQLite interrupt-and-resume DurableJobStore
│   ├── cli.py                # CLI commands: verify, audit
│   ├── futureagi_hooks.py    # Future AGI TraceAI, Evals, and Guardrail adapters
│   ├── parser.py             # DOI, quoted/APA title, author, and year parser
│   └── resolver.py           # Live Crossref + OpenAlex REST resolvers
├── examples/
│   └── sample_citations.txt  # 5-citation sample input for quick CLI testing
├── tests/
│   ├── test_unit_citeguard.py   # 13 deterministic offline unit tests
│   └── test_live_benchmark.py   # 9 live adversarial Crossref/OpenAlex cases + resume check
├── citeguard_cli.py          # Standalone CLI launcher
├── demo_runner.py            # One-command full demo + JSON/Markdown report generator
├── requirements-futureagi.txt
├── .env.example
├── LICENSE
└── README.md
```

## License

MIT License — see [LICENSE](LICENSE).
