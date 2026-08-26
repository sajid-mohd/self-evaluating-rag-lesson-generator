"""
The evaluator. Six hard pass/fail checks, no partial credit.

Three are deterministic (plain Python, zero LLM cost, instant, and
trivially explainable to a human reviewer). Three require semantic
judgment and are judged by an LLM in a single batched, structured-output
call rather than three separate calls.
"""

import json
import re
from pathlib import Path
from typing import List, Tuple

import textstat
from pydantic import BaseModel, ValidationError

# Imported at module level so tests can patch it via patch("src.rubric.chat")
from .llm import chat
from .state import CheckResult

# ---------------------------------------------------------------------------
# Grounding: Semantic RAG retrieval over reference knowledge chunks.
# ---------------------------------------------------------------------------

REFERENCE_DIR = Path(__file__).parent.parent / "reference"


def get_reference_context(topic: str, top_k: int = 4) -> str:
    """Retrieve top-k relevant knowledge chunks, falling back to direct file load."""
    try:
        from .rag.retriever import retrieve, format_retrieved_context
        chunks = retrieve(topic, top_k=top_k)
        return format_retrieved_context(chunks)
    except Exception:
        fallback_path = REFERENCE_DIR / "rag_reference.md"
        if fallback_path.exists():
            return fallback_path.read_text(encoding="utf-8")
        return "No reference context available."


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------

TOPIC_KEY_POINTS = {
    "rag": [
        (r"\bembedding", "explains what an embedding is"),
        (r"\bvector\s*(database|store)", "explains what a vector database is"),
        (r"\bretriev", "covers the retrieval step"),
        (r"\bhallucinat", "explains why grounding matters (hallucination)"),
        (r"\bexample|imagine|for instance|let'?s say", "includes a worked example"),
    ]
}

JARGON_TERMS = [
    "embedding", "vector", "retrieval", "hallucination", "chunk", "LLM", "token"
]
DEFINER_PATTERNS = [
    r"\bmeans\b", r"\bis a\b", r"\bis the\b", r"\brefers to\b",
    r"\bi\.e\.\b", r"\bin other words\b", r"\(.*?\)", r":\s*\w",
]


def _term_is_defined_nearby(text: str, term: str, window: int = 150) -> bool:
    for match in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
        start = max(0, match.start() - window)
        end = min(len(text), match.end() + window)
        snippet = text[start:end]
        if any(re.search(p, snippet, flags=re.IGNORECASE) for p in DEFINER_PATTERNS):
            return True
    return False


def check_beginner_friendly(lesson: str) -> CheckResult:
    score = textstat.flesch_reading_ease(lesson)
    passed = score >= 55
    return CheckResult(
        name="beginner_friendly_language",
        passed=passed,
        reason=f"Flesch reading-ease score is {score:.1f} ({'≥' if passed else '<'} 55 required).",
        error=False,
        evidence=None,
    )


def check_no_unexplained_jargon(lesson: str) -> CheckResult:
    undefined = [
        t for t in JARGON_TERMS
        if re.search(re.escape(t), lesson, flags=re.IGNORECASE)
        and not _term_is_defined_nearby(lesson, t)
    ]
    passed = len(undefined) == 0
    reason = (
        "All jargon terms used are defined nearby."
        if passed
        else f"Used without a nearby definition: {', '.join(undefined)}."
    )
    return CheckResult(name="no_unexplained_jargon", passed=passed, reason=reason, error=False, evidence=None)


def check_covers_key_points(lesson: str, topic: str) -> CheckResult:
    key = topic.strip().lower()
    checklist = TOPIC_KEY_POINTS.get(
        next((k for k in TOPIC_KEY_POINTS if k in key), "rag"), []
    )
    missing = [
        desc
        for pattern, desc in checklist
        if not re.search(pattern, lesson, flags=re.IGNORECASE)
    ]
    passed = len(missing) == 0
    reason = (
        "All required key points are present."
        if passed
        else f"Missing: {'; '.join(missing)}."
    )
    return CheckResult(name="covers_key_points", passed=passed, reason=reason, error=False, evidence=None)


def run_deterministic_checks(lesson: str, topic: str) -> List[CheckResult]:
    return [
        check_beginner_friendly(lesson),
        check_no_unexplained_jargon(lesson),
        check_covers_key_points(lesson, topic),
    ]


# ---------------------------------------------------------------------------
# LLM-judged semantic checks
# ---------------------------------------------------------------------------

class EvaluationError(Exception):
    """Raised when the evaluator itself fails (e.g., malformed output)."""
    pass


class LLMCheck(BaseModel):
    passed: bool
    reason: str
    evidence: str


class LLMJudgment(BaseModel):
    accurate_grounded: LLMCheck
    teaches_by_example: LLMCheck
    coherent_flow: LLMCheck


JUDGE_SYSTEM_PROMPT = """\
You are a strict educational content evaluator.

Your task is to judge the generated lesson against the supplied retrieved
evidence and rubric.

Do not reward the lesson for sounding confident.
Do not assume unsupported facts are true.
Do not use outside knowledge when judging groundedness unless explicitly allowed.

For each semantic criterion:
- return true only when the criterion clearly passes
- return false when it does not
- provide a concise factual reason
- provide a concise quote or evidence from the text to back up the reason

You MUST return a JSON object matching this exact structure. Do not return markdown fences. Do not return explanations outside the JSON.

EXAMPLE JSON:
{
  "accurate_grounded": {
    "passed": false,
    "reason": "The lesson makes a claim about X which contradicts the reference.",
    "evidence": "Lesson states: 'RAG guarantees 100% accuracy'."
  },
  "teaches_by_example": {
    "passed": true,
    "reason": "The lesson includes a concrete example of a chatbot.",
    "evidence": "Example: 'A software company builds a customer-support chatbot...'"
  },
  "coherent_flow": {
    "passed": false,
    "reason": "The lesson jumps from definitions to history without flow.",
    "evidence": "Section 2 immediately introduces cosine similarity before defining a vector."
  }
}

CRITERIA:

1. accurate_grounded:
RAG reduces the chance of unsupported answers, it does NOT guarantee factual correctness.
PASS only if important factual claims are supported by the retrieved evidence (SUPPORTED).
FAIL if:
- a factual claim contradicts the retrieved evidence (CONTRADICTED)
- a claim is fabricated (UNSUPPORTED)
- the lesson says something with certainty that the evidence does not support
- the lesson makes a technical claim that is clearly false
- the lesson claims RAG 'guarantees correctness' or 'eliminates hallucinations'

2. teaches_by_example:
PASS only if the lesson contains a specific, understandable example
that actually demonstrates the concept.
A vague statement such as "for example, businesses can use RAG"
does not automatically count as a worked example.

3. coherent_flow:
PASS only if the lesson teaches the learner in a logical progression,
such as what -> why -> how -> example.
FAIL if the lesson jumps between unrelated ideas or introduces advanced
concepts without explanation.\
"""


def parse_llm_judgment(raw_text: str) -> LLMJudgment:
    """Safely extract and parse the structured LLM output, with fallbacks."""
    raw_text = raw_text.strip()
    if not raw_text:
        raise EvaluationError("Empty response from evaluator")

    # 1. Try direct parse
    try:
        data = json.loads(raw_text, strict=False)
        return LLMJudgment.model_validate(data)
    except (json.JSONDecodeError, ValidationError, ValueError):
        pass

    # 2. Try markdown code fence extraction
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1), strict=False)
            return LLMJudgment.model_validate(data)
        except (json.JSONDecodeError, ValidationError, ValueError):
            pass

    # 3. Try finding curly braces directly
    match = re.search(r'(\{.*\})', raw_text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1), strict=False)
            return LLMJudgment.model_validate(data)
        except (json.JSONDecodeError, ValidationError, ValueError):
            pass

    # Give up
    snippet = raw_text[:100] + ("..." if len(raw_text) > 100 else "")
    raise EvaluationError(f"Failed to parse structured output. Raw response snippet: {snippet}")


def run_llm_judge(
    lesson: str, reference_context: str, model: str, max_retries: int = 2
) -> Tuple[List[CheckResult], int]:
    """
    Evaluate using the LLM with native structured output + defensive parsing.
    Distinguishes evaluator parsing errors (CONTENT_ERROR) from rubric failures (CONTENT_FAIL).
    """
    last_exc: Exception | None = None
    calls_made = 0
    
    for attempt in range(1, max_retries + 1):
        calls_made += 1
        try:
            raw_text = chat(
                model=model,
                system=JUDGE_SYSTEM_PROMPT,
                user=f"RETRIEVED REFERENCE PASSAGES:\n{reference_context}\n\nLESSON TO JUDGE:\n{lesson}",
                max_tokens=500,
                response_schema=LLMJudgment
            )
            
            parsed = parse_llm_judgment(raw_text)

            return [
                CheckResult(
                    name="accurate_grounded",
                    passed=parsed.accurate_grounded.passed,
                    reason=parsed.accurate_grounded.reason,
                    error=False,
                    evidence=parsed.accurate_grounded.evidence,
                ),
                CheckResult(
                    name="teaches_by_example",
                    passed=parsed.teaches_by_example.passed,
                    reason=parsed.teaches_by_example.reason,
                    error=False,
                    evidence=parsed.teaches_by_example.evidence,
                ),
                CheckResult(
                    name="coherent_flow",
                    passed=parsed.coherent_flow.passed,
                    reason=parsed.coherent_flow.reason,
                    error=False,
                    evidence=parsed.coherent_flow.evidence,
                ),
            ], calls_made
        except EvaluationError as exc:
            last_exc = exc
            # Safe retry on parser error
            continue
        except RuntimeError as exc:
            # If the API provider (like Groq) enforces JSON mode at the API level and fails, 
            # it throws a 400 RuntimeError. Treat it as a parsing error so we can retry safely.
            if "json" in str(exc).lower():
                last_exc = EvaluationError(f"Provider API rejected output as invalid JSON: {exc}")
                continue
            # Immediate bubble-up for other API network/quota errors
            raise

    # All retries failed — register as EVALUATOR_ERROR, not a content FAIL
    reason = f"Evaluator returned malformed structured output after {max_retries} attempts: {last_exc}"
    return [
        CheckResult(name="accurate_grounded", passed=False, reason=reason, error=True, evidence=None),
        CheckResult(name="teaches_by_example", passed=False, reason=reason, error=True, evidence=None),
        CheckResult(name="coherent_flow", passed=False, reason=reason, error=True, evidence=None),
    ], calls_made


def run_full_rubric(
    lesson: str,
    topic: str,
    reference_context: str,
    evaluator_model: str,
) -> Tuple[List[CheckResult], bool, int]:
    if not lesson or not lesson.strip():
        failed = [
            CheckResult(name="beginner_friendly_language", passed=False, reason="Empty lesson.", error=False, evidence=None),
            CheckResult(name="no_unexplained_jargon", passed=False, reason="Empty lesson.", error=False, evidence=None),
            CheckResult(name="covers_key_points", passed=False, reason="Empty lesson.", error=False, evidence=None),
            CheckResult(name="accurate_grounded", passed=False, reason="Empty lesson.", error=False, evidence=None),
            CheckResult(name="teaches_by_example", passed=False, reason="Empty lesson.", error=False, evidence=None),
            CheckResult(name="coherent_flow", passed=False, reason="Empty lesson.", error=False, evidence=None),
        ]
        return failed, False, 0

    results = run_deterministic_checks(lesson, topic)
    llm_results, calls = run_llm_judge(lesson, reference_context, evaluator_model)
    results += llm_results
    
    # A lesson only completely passes if ALL checks passed AND there are zero evaluator errors
    all_passed = all(r["passed"] and not r.get("error", False) for r in results)
    
    return results, all_passed, calls
