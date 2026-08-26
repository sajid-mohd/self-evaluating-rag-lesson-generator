# Self-Evaluating Lesson Content Generator

> **Assignment goal**: Given a topic (e.g. *"Introduction to RAG"*), generate a beginner-friendly lesson, evaluate it against hard pass/fail quality checks, regenerate when it fails, persist rejection history across runs, and only ship content that passes the full quality gate.

This project demonstrates **RAG + Agentic workflow + Evaluation + Regeneration + Memory + Self-evolution** in a single, local Python pipeline.

---

## Quickstart

```bash
# 1. Clone and install
git clone <repo>
cd rag-lesson-gen
pip install -r requirements.txt

# 2. Configure your LLM provider (free tier available)
cp .env.example .env
# Edit .env — set PROVIDER and the matching API key

# 3. Run
python main.py --topic "Introduction to RAG"
```

The FAISS index is built automatically on first run — no extra setup needed.

---

## Architecture

```
                ┌──────────────────────────────────────────────────────┐
                │              DUAL-MEMORY SYSTEM                      │
                │                                                       │
                │  ① Knowledge Memory         ② Experience Memory      │
                │  FAISS + MiniLM             logs/memory.json         │
                │  "What should it know?"     "What did it learn?"     │
                └──────────────────┬──────────────────────┬────────────┘
                                   │                      │
                            RAG retrieval           Adaptive guidance
                                   │                      │
                                   ▼                      ▼
         Topic → ┌─────────────────────────────────────────────────────────┐
                 │                  LangGraph State Machine                 │
                 │                                                          │
                 │   retrieve → generate → evaluate ──pass──► finalize_pass │
                 │                  ▲          │                    │       │
                 │                  │         fail                  │       │
                 │                  │          ▼                    │       │
                 │             log_rejection ──give_up─► finalize_giveup   │
                 │                  ▲                               │       │
                 │                  │         system_error          │       │
                 │                  └───────────┼───────────────────┘       │
                 │                              ▼                           │
                 │                      finalize_system_error               │
                 │                              │                           │
                 │                              ▼                           │
                 │                             save → END                   │
                 └─────────────────────────────────────────────────────────┘
```

### Knowledge Memory — RAG (FAISS + Sentence Transformers)

The retriever uses **query expansion** — short topic strings are enriched with pedagogical sub-topics (what is it, why it matters, embeddings, hallucinations, examples) before embedding to improve recall.

Both **generation** and **evaluation** are grounded in retrieved passages — the system teaches what it retrieves, and judges what it taught.

### Experience Memory — Failure History

`logs/memory.json` persists every run result. Before generation, `get_adaptive_guidance()` surfaces checks that have failed ≥25% of the time across the last 20 runs and injects that warning into the generation prompt — the system learns from its own past mistakes.

### Quality Gate — Six Hard Pass/Fail Checks

| # | Check | Method |
|---|-------|--------|
| 1 | `beginner_friendly_language` | Flesch reading-ease ≥ 55 (deterministic) |
| 2 | `no_unexplained_jargon` | Regex proximity — jargon must be defined nearby (deterministic) |
| 3 | `covers_key_points` | Topic checklist — embedding, vector store, retrieval, hallucination, example (deterministic) |
| 4 | `accurate_grounded` | LLM judge: every claim must be consistent with retrieved passages |
| 5 | `teaches_by_example` | LLM judge: at least one concrete scenario or example |
| 6 | `coherent_flow` | LLM judge: logical what→why→how→example order |

Checks 4–6 are batched into **one** LLM call (one JSON object, one round-trip). Normally one generation call and one evaluation call are made per generation attempt. Evaluator recovery retries and provider errors can increase the actual call count; the pipeline records generation and evaluation calls separately.

---

## Design Decisions & Trade-offs

1. **Lightweight RAG**: Used FAISS + SentenceTransformers locally. Avoided Pinecone/Qdrant to eliminate external infrastructure dependencies for a simple take-home project.
2. **Batched Evaluation**: Evaluator combines three semantic checks into a single structured LLM call. This reduces API costs, limits network latency, and forces the model to evaluate holistically in one pass.
3. **Explicit Call Accounting**: The system natively counts API calls explicitly, separating generation calls from evaluation calls, ensuring true cost and latency are visible to operators.
4. **Resilient JSON Parsing**: Implemented robust extraction for LLM JSON, including handling markdown fences (```json), escaping anomalies, and fallback strict=False parsing to combat open-source model quirks.

## Failure Taxonomy & Recovery

To prevent conflating system errors with content errors, the project implements a strict taxonomy:

| Failure Type | Description | System Response | Consumes Retries? |
|--------------|-------------|-----------------|-------------------|
| **Content Failure** | The generated lesson fails one or more rubric checks. | Enters targeted regeneration loop. | Yes |
| **API Failure (Gen)** | Network timeout, 500 error, or provider outage during generation. | Aborts pipeline cleanly as `SYSTEM_ERROR`. | No |
| **Evaluator Failure** | Evaluator returns malformed JSON repeatedly or API fails. | Aborts pipeline cleanly as `SYSTEM_ERROR`. | No |
| **Corrupted Memory** | `logs/memory.json` is tampered with or malformed. | Wipes memory cleanly and proceeds. | No |
| **Empty Retrieval** | No chunks retrieved from FAISS (missing reference). | Aborts pipeline cleanly as `SYSTEM_ERROR`. | No |

*A failing evaluator MUST NEVER count as a failing lesson.*

---

## CLI Demos & Commands

The CLI provides targeted commands to demonstrate specific behaviors without waiting for organic API failures.

```bash
# 1. Normal run with up to 2 retries (3 total attempts)
python main.py --topic "Introduction to RAG"

# 2. Demo bad generator + targeted retry
# Injects a deliberately bad prompt constraint to force attempt 1 to fail, 
# then uses targeted feedback to pass on attempt 2.
python main.py --demo-bad-lesson

# 3. Demo evaluator crashing gracefully
# Mocks an evaluator that repeatedly returns malformed JSON.
# Proves that evaluator errors abort the pipeline with SYSTEM_ERROR and 0 content retries used.
python main.py --demo-evaluator-error

# 4. Show cross-run failure memory
python main.py --show-memory
```

---

## Testing

The project uses `pytest` for fast, hermetic testing (0 external API calls):

```bash
pytest tests/
```

Test suite covers:
- Pipeline routing logic and bounded retries
- Evaluator JSON parsing, resilience, and explicit SYSTEM_ERROR fallback
- System API bounds checking (retrieval == 0, generation errors)
- Regex heuristic checks for unexplained jargon
- Flesch reading-ease verification
