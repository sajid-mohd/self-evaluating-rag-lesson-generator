"""
The agentic loop, wired as a LangGraph state machine.

    retrieve -> generate -> evaluate --pass--> finalize_pass --> save --> END
                    ^                  |
                    |                fail
                    |                  v
                    +---retry--- log_rejection --give_up--> finalize_giveup --> save --> END

Termination is guaranteed by construction: `attempt` increments once per
`generate` call, and `decide_after_log` only allows a retry while
`attempt < max_retries + 1`. There is no path back to `generate` once that
bound is hit, so the graph always reaches END in at most `max_retries + 1`
generation calls.
"""

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


from langgraph.graph import StateGraph, END

from .state import LessonState
from .memory import get_adaptive_guidance, record_run
from .rubric import run_full_rubric
from .prompts import GENERATION_SYSTEM_PROMPT, build_generation_prompt
from .llm import chat, get_default_models
from .rag import retrieve, format_retrieved_context

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
LOG_DIR = PROJECT_ROOT / "logs"

GENERATOR_MODEL, EVALUATOR_MODEL = get_default_models()


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _step(n: int, total: int, label: str, status: str = "") -> None:
    dots = "." * max(1, 36 - len(label))
    suffix = f" {status}" if status else ""
    print(f"  [{n}/{total}] {label} {dots}{suffix}")


def _section(title: str) -> None:
    print(f"\n  {title}")
    print("  " + "─" * 40)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def node_retrieve(state: LessonState) -> dict:
    _step(1, 5, "Retrieving knowledge (FAISS + SentenceTransformers)", "")
    topic = state["topic"]
    
    try:
        chunks = retrieve(topic, top_k=4)
        if not chunks:
            print("       ✗ No chunks retrieved from FAISS.")
            return {
                "system_error": "No reference material retrieved.",
                "system_error_stage": "retrieval",
                "attempt": 0,
                "generation_llm_calls": 0,
                "evaluation_llm_calls": 0,
            }
    except Exception as exc:
        print(f"       ✗ FAISS Retrieval error: {exc}")
        return {
            "system_error": f"FAISS Retrieval error: {exc}",
            "system_error_stage": "retrieval",
            "attempt": 0,
            "generation_llm_calls": 0,
            "evaluation_llm_calls": 0,
        }

    formatted_context = format_retrieved_context(chunks)

    print("  " + " " * 49 + "✓")
    for c in chunks:
        title = c.get("title", "Chunk")
        score = c.get("score")
        score_text = f" (similarity: {score:.2f})" if score is not None else ""
        print(f"       • {title}{score_text}")

    return {
        "reference_context": formatted_context,
        "retrieved_chunks": chunks,
        "system_guidance": get_adaptive_guidance(topic),
        "attempt": 0,
        "generation_llm_calls": 0,
        "evaluation_llm_calls": 0,
        "rejection_log": [],
        "failure_summary": "",
    }



def node_generate(state: LessonState) -> dict:
    attempt_num = state.get("attempt", 0) + 1
    if attempt_num == 1:
        _step(2, 5, "Generating lesson", "✓")
    else:
        print(f"\n  ↺  Retry attempt {attempt_num} ...")
        _step(2, 5, "Regenerating lesson (targeted fix)", "✓")

    prompt = build_generation_prompt(
        topic=state["topic"],
        reference_context=state["reference_context"],
        adaptive_guidance=state.get("system_guidance", ""),
        feedback_from_previous_attempt=state.get("failure_summary", ""),
    )
    calls = state.get("generation_llm_calls", 0) + 1
    
    if state["topic"] == "__DEMO_BAD_LESSON__" and attempt_num == 1:
        # Mocking the first generation attempt to return a deliberately broken lesson
        from src.prompts import DELIBERATELY_BROKEN_LESSON
        return {"lesson": DELIBERATELY_BROKEN_LESSON, "attempt": attempt_num, "generation_llm_calls": calls}

    try:
        lesson = chat(
            model=GENERATOR_MODEL,
            system=GENERATION_SYSTEM_PROMPT,
            user=prompt,
            max_tokens=1500,
        )
        if state["topic"] == "__DEMO_EVAL_ERROR__":
            lesson += "\n__DEMO_EVAL_ERROR__"
        return {"lesson": lesson, "attempt": attempt_num, "generation_llm_calls": calls}
    except Exception as exc:
        print(f"\n  ✗ Generation API error: {exc}")
        return {
            "attempt": attempt_num, 
            "generation_llm_calls": calls,
            "system_error": f"Generation API error: {exc}",
            "system_error_stage": "generation"
        }


def node_evaluate(state: LessonState) -> dict:
    _step(3, 5, "Evaluating lesson", "")

    try:
        results, all_passed, calls = run_full_rubric(
            lesson=state["lesson"],
            topic=state["topic"],
            reference_context=state["reference_context"],
            evaluator_model=EVALUATOR_MODEL,
        )
    except Exception as exc:
        print(f"\n  ✗ Evaluation API error: {exc}")
        return {
            "evaluation_llm_calls": state.get("evaluation_llm_calls", 0) + 1,
            "system_error": f"Evaluation API error: {exc}",
            "system_error_stage": "evaluation"
        }

    status = "✓" if all_passed else "✗"
    print(f"\r  [3/5] Evaluating lesson {'.' * 26} {status}")

    failure_summary = ""
    # Check if there were evaluator errors explicitly
    has_evaluator_error = any(r.get("error") for r in results)

    if not all_passed:
        failed = [r for r in results if not r["passed"]]
        failure_summary = "\n".join(
            f"- {r['name']}: {r['reason']}" for r in failed
        )
        _section("FAILED CHECKS")
        for r in failed:
            mark = "⚠" if r.get("error") else "✗"
            print(f"  {mark}  {r['name']}")
            print(f"       {r['reason']}")
            if r.get("evidence"):
                print(f"       Evidence: {r['evidence']}")

    eval_calls = state.get("evaluation_llm_calls", 0) + calls
    
    # If the evaluator failed completely (malformed JSON after retries), we treat it as a system error 
    # so we don't accidentally regenerate
    if has_evaluator_error:
        return {
            "check_results": results,
            "all_passed": False,
            "failure_summary": failure_summary,
            "evaluation_llm_calls": eval_calls,
            "system_error": "Evaluator failed to return valid structured output after retries.",
            "system_error_stage": "evaluation"
        }

    return {
        "check_results": results,
        "all_passed": all_passed,
        "failure_summary": failure_summary,
        "evaluation_llm_calls": eval_calls,
    }


def node_log_rejection(state: LessonState) -> dict:
    entry = {
        "attempt": state["attempt"],
        "failed_checks": [r["name"] for r in state["check_results"] if not r["passed"]],
        "reasons": {
            r["name"]: r["reason"]
            for r in state["check_results"]
            if not r["passed"]
        },
    }
    return {"rejection_log": state.get("rejection_log", []) + [entry]}


def node_finalize_pass(state: LessonState) -> dict:
    _step(4, 5, "Recording outcome", "✓")
    return {"final_status": "shipped"}


def node_finalize_giveup(state: LessonState) -> dict:
    _step(4, 5, "Recording outcome (max retries reached)", "✓")
    return {"final_status": "failed_after_max_retries"}

def node_finalize_system_error(state: LessonState) -> dict:
    _step(4, 5, f"Recording system error ({state.get('system_error_stage', 'unknown')})", "✗")
    return {"final_status": "system_error"}


def node_save(state: LessonState) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    slug = re.sub(r"[^a-z0-9]+", "-", state["topic"].lower()).strip("-")
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")

    lesson_path = OUTPUT_DIR / f"{slug}.md"
    lesson_path.write_text(state.get("lesson", "No lesson generated due to system error."), encoding="utf-8")

    log_path = LOG_DIR / f"{slug}_{timestamp}_rejection_log.json"
    log_path.write_text(
        json.dumps(
            {
                "topic": state["topic"],
                "timestamp": timestamp,
                "provider": os.environ.get("PROVIDER", "groq").upper(),
                "generator_model": GENERATOR_MODEL,
                "evaluator_model": EVALUATOR_MODEL,
                "max_generation_retries": state.get("max_retries", 2),
                "evaluator_retry_budget": 2,  # MAX_EVALUATOR_RETRIES
                "generation_attempts": state.get("attempt", 0),
                "generation_llm_calls": state.get("generation_llm_calls", 0),
                "evaluation_llm_calls": state.get("evaluation_llm_calls", 0),
                "retrieved_chunk_count": len(state.get("retrieved_chunks", [])),
                "retrieved_chunks": [
                    {"title": c.get("title"), "score": c.get("score")} 
                    for c in state.get("retrieved_chunks", [])
                ],
                "final_status": state.get("final_status"),
                "system_error": state.get("system_error"),
                "system_error_stage": state.get("system_error_stage"),
                "final_check_results": state.get("check_results", []),
                "rejection_log": state.get("rejection_log", []),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    failed_checks_by_attempt = [
        entry["failed_checks"] for entry in state.get("rejection_log", [])
    ]
    
    failure_types = []
    if state.get("system_error_stage"):
        failure_types.append(state["system_error_stage"])
    
    record_run(
        state["topic"],
        state.get("attempt", 0),
        state.get("final_status"),
        failed_checks_by_attempt,
        failure_types=failure_types
    )

    _step(5, 5, "Saving outputs", "✓")
    print(f"\n  📄  Lesson  → {lesson_path}")
    print(f"  📋  Log    → {log_path}")
    return {}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def decide_after_retrieve(state: LessonState) -> str:
    if state.get("system_error"):
        return "system_error"
    return "ok"

def decide_after_generate(state: LessonState) -> str:
    if state.get("system_error"):
        return "system_error"
    return "ok"

def decide_after_eval(state: LessonState) -> str:
    if state.get("system_error"):
        return "system_error"
    return "pass" if state["all_passed"] else "fail"


def decide_after_log(state: LessonState) -> str:
    max_retries = state.get("max_retries", 2)
    if state["attempt"] >= max_retries + 1:
        return "give_up"
    return "retry"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(LessonState)

    graph.add_node("retrieve", node_retrieve)
    graph.add_node("generate", node_generate)
    graph.add_node("evaluate", node_evaluate)
    graph.add_node("log_rejection", node_log_rejection)
    graph.add_node("finalize_pass", node_finalize_pass)
    graph.add_node("finalize_giveup", node_finalize_giveup)
    graph.add_node("finalize_system_error", node_finalize_system_error)
    graph.add_node("save", node_save)

    graph.set_entry_point("retrieve")
    
    graph.add_conditional_edges(
        "retrieve",
        decide_after_retrieve,
        {"ok": "generate", "system_error": "finalize_system_error"}
    )
    
    graph.add_conditional_edges(
        "generate",
        decide_after_generate,
        {"ok": "evaluate", "system_error": "finalize_system_error"}
    )

    graph.add_conditional_edges(
        "evaluate",
        decide_after_eval,
        {"pass": "finalize_pass", "fail": "log_rejection", "system_error": "finalize_system_error"},
    )
    graph.add_conditional_edges(
        "log_rejection",
        decide_after_log,
        {"retry": "generate", "give_up": "finalize_giveup"},
    )

    graph.add_edge("finalize_pass", "save")
    graph.add_edge("finalize_giveup", "save")
    graph.add_edge("finalize_system_error", "save")
    graph.add_edge("save", END)

    return graph.compile()


def run_pipeline(topic: str, max_retries: int = 2) -> LessonState:
    provider = os.environ.get("PROVIDER", "groq").upper()
    print("\n  ╭" + "─" * 42 + "╮")
    print("  │  SELF-EVALUATING LESSON GENERATOR        │")
    print("  ╰" + "─" * 42 + "╯")
    print(f"\n  Topic    : {topic}")
    print(f"  Learner  : 12th-grade beginner (India, non-English-medium)")
    print(f"  Provider : {provider}  |  Generator: {GENERATOR_MODEL}  |  Evaluator: {EVALUATOR_MODEL}")
    print(f"  Budget   : up to {max_retries + 1} generation attempt(s)\n")

    app = build_graph()
    initial_state: LessonState = {"topic": topic, "max_retries": max_retries}
    final_state = app.invoke(initial_state)
    return final_state
