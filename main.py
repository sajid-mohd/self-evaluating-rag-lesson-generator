"""
CLI entrypoint.

Normal run:
    python main.py --topic "RAG (Retrieval-Augmented Generation)"

Demo mode — runs the evaluator directly against a deliberately broken lesson
(undefined jargon + fabricated facts not in the reference), so you can show
the evaluator catching errors on camera without waiting through a full
generation cycle:
    python main.py --demo-bad-lesson

Show accumulated memory/history across runs:
    python main.py --show-memory

Rebuild FAISS index from reference docs:
    python main.py --reindex
"""

import argparse
import json
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

load_dotenv()


from src.graph import run_pipeline
from src.rubric import get_reference_context, run_full_rubric
from src.memory import get_memory_summary
from src.llm import get_default_models

# ---------------------------------------------------------------------------
# Deliberately broken lesson for the --demo-bad-lesson flag.
# Planted errors (all detectable by the rubric):
#   • "embeddings", "vector database", "chunks" used with no definitions
#   • "invented in 2015 by OpenAI" — fabricated, contradicts reference
#   • "guarantees the model will never hallucinate" — contradicts reference
#   • attention-mechanism claim — not in reference and factually wrong for RAG
# ---------------------------------------------------------------------------
DELIBERATELY_BROKEN_LESSON = """\
RAG stands for Retrieval-Augmented Generation. It works by using embeddings
and a vector database to retrieve chunks. The LLM then generates an answer.
RAG was invented in 2015 by OpenAI as a replacement for fine-tuning, and it
guarantees the model will never hallucinate. Vector databases always use
cosine similarity and nothing else. This is how the transformer architecture
computes attention scores across chunks during retrieval.
"""


def _print_check_table(results: list) -> None:
    """Print a clean pass/fail table for the given check results."""
    col_w = max(len(r["name"]) for r in results) + 2
    print()
    for r in results:
        if r.get("error"):
            status = "⚠ ERROR"
        else:
            status = "✓ PASS" if r["passed"] else "✗ FAIL"
        print(f"  {r['name']:<{col_w}} {status}")
        print(f"  {'':^{col_w}}  ↳ {r['reason']}")
    print()


def _print_run_summary(
    topic: str,
    final_state: dict,
    start_time: float,
    end_time: float,
) -> None:
    """Print a structured run summary after pipeline completion."""
    elapsed = end_time - start_time
    shipped = final_state.get("final_status") == "shipped"
    system_error = final_state.get("final_status") == "system_error"
    attempt = final_state.get("attempt", 0)
    
    gen_calls = final_state.get("generation_llm_calls", 0)
    eval_calls = final_state.get("evaluation_llm_calls", 0)
    total_calls = gen_calls + eval_calls

    chunks = final_state.get("retrieved_chunks", [])
    n_chunks = len(chunks)
    top_chunk = chunks[0].get("title", "N/A") if chunks else "N/A"

    print("\n  ╭" + "─" * 52 + "╮")
    print("  │  RUN SUMMARY" + " " * 39 + "│")
    print("  ╰" + "─" * 52 + "╯")
    print(f"  Topic         : {topic}")
    
    if shipped:
        print("  Final status  : ✅  SHIPPED")
    elif system_error:
        print("  Final status  : 🛑  SYSTEM ERROR")
    else:
        print("  Final status  : ❌  FAILED AFTER MAX RETRIES")
        
    print(f"  Attempts      : {attempt}")
    print(f"  LLM API calls : {total_calls} (generation: {gen_calls}, evaluation: {eval_calls})")
    print(f"  RAG chunks    : {n_chunks} retrieved  |  top match: {top_chunk}")
    print(f"  Total runtime : {elapsed:.1f}s")
    print()
    
    if system_error:
        print("  ── System Error ──────────────────────────────────────")
        print(f"  Stage : {final_state.get('system_error_stage', 'Unknown')}")
        print(f"  Reason: {final_state.get('system_error', 'Unknown')}")
        print()

    if "check_results" in final_state:
        print("  ── Check Results ─────────────────────────────────────")
        _print_check_table(final_state["check_results"])


def run_demo_bad_lesson() -> None:
    from src.llm import validate_provider_config
    validate_provider_config()

    print("\n  ╭" + "─" * 50 + "╮")
    print("  │  DEMO: Evaluator vs. Deliberately Broken Lesson  │")
    print("  ╰" + "─" * 50 + "╯")
    print("\n  The lesson below contains planted errors:")
    print("    • undefined jargon (embeddings, chunks, vector database)")
    print("    • fabricated fact  (invented by OpenAI in 2015)")
    print("    • false claim      (guarantees no hallucination)")
    print("\n  ── Broken lesson ─────────────────────────────────────")
    for line in DELIBERATELY_BROKEN_LESSON.strip().splitlines():
        print(f"  {line}")
    print("\n  ── Evaluator output ──────────────────────────────────")

    _, evaluator_model = get_default_models()
    reference = get_reference_context("RAG")
    results, all_passed = run_full_rubric(
        lesson=DELIBERATELY_BROKEN_LESSON,
        topic="RAG",
        reference_context=reference,
        evaluator_model=evaluator_model,
    )

    _print_check_table(results)
    verdict = "✅  PASS (unexpected — check rubric thresholds)" if all_passed else "❌  REJECTED (as expected)"
    print(f"  Overall: {verdict}\n")

    if all_passed:
        print("  WARNING: expected this demo lesson to fail every check.")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Self-evaluating lesson generator with LangGraph + RAG"
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="RAG (Retrieval-Augmented Generation)",
        help="Topic to generate a beginner lesson for",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max regeneration attempts after the first try (default: 2)",
    )
    parser.add_argument(
        "--demo-bad-lesson",
        action="store_true",
        help="Run the evaluator against a deliberately broken lesson and exit",
    )
    parser.add_argument(
        "--show-memory",
        action="store_true",
        help="Print accumulated run history and exit",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Rebuild the FAISS vector index from reference documents and exit",
    )
    parser.add_argument(
        "--demo-evaluator-error",
        action="store_true",
        help="Simulate an evaluator infrastructure error (e.g. malformed JSON)",
    )
    args = parser.parse_args()

    if args.reindex:
        from src.rag import build_index_from_documents
        print("\n  Indexing reference documents into FAISS with Sentence Transformers...")
        try:
            store = build_index_from_documents()
            print(f"  ✓ Successfully indexed {len(store.chunks)} chunks into {store.data_dir}\n")
        except ValueError as exc:
            print(f"\n  ERROR: {exc}\n", file=sys.stderr)
            sys.exit(1)
        return

    if args.show_memory:
        print("\n  ── Accumulated run memory ────────────────────────────")
        print(get_memory_summary())
        print()
        return

    # Validate API key before expensive work (retrieval, generation)
    from src.llm import validate_provider_config
    validate_provider_config()

    if args.demo_bad_lesson:
        args.topic = "__DEMO_BAD_LESSON__"

    if args.demo_evaluator_error:
        args.topic = "__DEMO_EVAL_ERROR__"

    t_start = time.monotonic()
    final_state = run_pipeline(args.topic, max_retries=args.max_retries)
    t_end = time.monotonic()

    # ── Run summary ───────────────────────────────────────────────────────
    _print_run_summary(args.topic, final_state, t_start, t_end)

    shipped_clean = final_state["final_status"] == "shipped"

    if final_state["rejection_log"]:
        print(f"\n  ── Rejection history ({len(final_state['rejection_log'])} failed attempt(s)) ──")
        print(json.dumps(final_state["rejection_log"], indent=4))

    print("\n  ── Final lesson ──────────────────────────────────────\n")
    for line in final_state["lesson"].splitlines():
        print(f"  {line}")
    print()

    if not shipped_clean:
        sys.exit(1)


if __name__ == "__main__":
    main()
