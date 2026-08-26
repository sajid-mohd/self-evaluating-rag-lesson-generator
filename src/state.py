"""Shared state that flows through every node in the LangGraph pipeline."""

from typing import TypedDict, List, Dict, Optional


class CheckResult(TypedDict):
    name: str
    passed: bool
    reason: str
    error: bool
    evidence: Optional[str]


class LessonState(TypedDict, total=False):
    # Input
    topic: str

    # Retrieved grounding context for this topic (FAISS semantic retrieval)
    reference_context: str
    retrieved_chunks: List[Dict]

    # Working content
    lesson: str
    system_guidance: str  # adaptive guidance pulled from cross-run memory

    # Evaluation
    check_results: List[CheckResult]
    all_passed: bool
    failure_summary: str  # human-readable, fed back into regeneration prompt

    # Loop control
    attempt: int
    max_retries: int

    # API Tracking
    generation_llm_calls: int
    evaluation_llm_calls: int
    
    # System Errors
    system_error: str
    system_error_stage: str

    # Output / logging
    rejection_log: List[Dict]  # one entry per failed attempt
    final_status: str  # "shipped", "failed_after_max_retries", "system_error"
