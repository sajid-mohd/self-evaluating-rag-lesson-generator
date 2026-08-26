"""
Mock-based pipeline tests.

These tests patch src.llm.chat (and src.rubric.chat, which is the same
function bound in the rubric module) so no real API key or network access
is required.

They verify: evaluator JSON resilience, retry logic, routing decisions,
node behaviour, and full end-to-end graph integration.

Run with:
    pytest tests/test_pipeline.py -v
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

from src.rubric import (
    run_deterministic_checks,
    run_full_rubric,
    run_llm_judge,
)
from src.graph import (
    decide_after_eval,
    decide_after_log,
    node_generate,
    node_evaluate,
    node_log_rejection,
    node_finalize_pass,
    node_finalize_giveup,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _good_judgment_json() -> str:
    """A well-formed LLM judgment that passes all three checks."""
    return json.dumps({
        "accurate_grounded": {"passed": True, "reason": "All claims match reference.", "evidence": "Doc quote"},
        "teaches_by_example": {"passed": True, "reason": "Has a chatbot example.", "evidence": "Doc quote"},
        "coherent_flow": {"passed": True, "reason": "Follows what-why-how-example.", "evidence": "Doc quote"},
    })


def _failing_judgment_json() -> str:
    """A well-formed LLM judgment that fails all three checks."""
    return json.dumps({
        "accurate_grounded": {"passed": False, "reason": "Contradicts reference on hallucination.", "evidence": "Doc quote"},
        "teaches_by_example": {"passed": False, "reason": "No concrete example provided.", "evidence": "Doc quote"},
        "coherent_flow": {"passed": False, "reason": "Jumps around with no flow.", "evidence": "Doc quote"},
    })


# A lesson that passes the Flesch reading-ease >= 55 test and all jargon checks.
# Short simple sentences score high on Flesch.
_SIMPLE_GOOD_LESSON = (
    "RAG is a way to help an AI. It is a short name. "
    "RAG means Retrieval Augmented Generation. "
    "An LLM is an AI that can write text. "
    "An embedding is a list of numbers. It shows the meaning of a word. "
    "A vector store is a place to keep embeddings. "
    "Retrieval means finding the right text. "
    "Hallucination is when an AI makes up false facts. RAG helps stop this. "
    "For example, think of a chatbot that helps you buy shoes. "
    "Without RAG, it does not know the new stock. "
    "With RAG, it gets the right info and tells you the truth. "
    "A chunk is a small part of a long text. "
    "RAG splits text into chunks and keeps them in the vector store. "
    "When you ask a question, RAG finds the best chunks and gives them to the LLM. "
    "The LLM reads the chunks and writes a good answer."
)


# ---------------------------------------------------------------------------
# Evaluator tests (with mocked LLM)
# ---------------------------------------------------------------------------

class TestRunFullRubric:
    @patch("src.rubric.chat")
    def test_empty_lesson_fails_all_checks(self, mock_chat):
        results, all_passed, calls = run_full_rubric("", "topic", "context", "model")
        assert not all_passed
        assert all(not r["passed"] for r in results)
        assert not mock_chat.called

    @patch("src.rubric.chat")
    def test_whitespace_only_lesson_fails_all_checks(self, mock_chat):
        results, all_passed, calls = run_full_rubric("   \n  ", "topic", "context", "model")
        assert not all_passed
        assert all(not r["passed"] for r in results)

    @patch("src.rubric.chat")
    def test_good_lesson_passes_all_checks(self, mock_chat):
        mock_chat.return_value = _good_judgment_json()
        results, all_passed, calls = run_full_rubric(_SIMPLE_GOOD_LESSON, "topic", "context", "model")
        assert all_passed
        assert all(r["passed"] for r in results)

    @patch("src.rubric.chat")
    def test_returns_six_checks_always(self, mock_chat):
        mock_chat.return_value = _good_judgment_json()
        results, all_passed, calls = run_full_rubric(_SIMPLE_GOOD_LESSON, "topic", "context", "model")
        assert len(results) == 6


# ---------------------------------------------------------------------------
# Graph node tests (with mocked chat)
# ---------------------------------------------------------------------------

class TestNodeGenerate:
    def _make_state(self, attempt: int = 0, failure_summary: str = "") -> dict:
        return {
            "topic": "Introduction to RAG",
            "reference_context": "Some reference.",
            "system_guidance": "",
            "failure_summary": failure_summary,
            "attempt": attempt,
        }

    def test_generate_first_attempt(self):
        with patch("src.graph.chat", return_value="Generated lesson content."):
            result = node_generate(self._make_state(attempt=0))
        assert result["lesson"] == "Generated lesson content."
        assert result["attempt"] == 1

    def test_generate_increments_attempt(self):
        with patch("src.graph.chat", return_value="Retry lesson."):
            result = node_generate(self._make_state(attempt=1))
        assert result["attempt"] == 2

    def test_generate_passes_feedback_on_retry(self):
        captured_prompt = []

        def capture_call(**kwargs):
            captured_prompt.append(kwargs.get("user", ""))
            return "New lesson."

        with patch("src.graph.chat", side_effect=capture_call):
            node_generate(self._make_state(attempt=1, failure_summary="Missing examples."))

        assert len(captured_prompt) == 1
        assert "Missing examples." in captured_prompt[0]


class TestNodeEvaluate:
    def _make_state_with_lesson(self, lesson: str) -> dict:
        return {
            "topic": "RAG",
            "lesson": lesson,
            "reference_context": "reference passages here",
        }

    def test_evaluate_passes(self):
        with patch("src.rubric.chat", return_value=_good_judgment_json()):
            result = node_evaluate(self._make_state_with_lesson(_SIMPLE_GOOD_LESSON))
        assert result["all_passed"] is True
        assert len(result["check_results"]) == 6
        assert result["failure_summary"] == ""

    def test_evaluate_fails(self):
        with patch("src.rubric.chat", return_value=_failing_judgment_json()):
            result = node_evaluate(self._make_state_with_lesson("Bad short lesson."))
        assert result["all_passed"] is False
        assert result["failure_summary"] != ""


# ---------------------------------------------------------------------------
# Router tests
# ---------------------------------------------------------------------------

class TestRouters:
    def test_decide_after_eval_pass(self):
        assert decide_after_eval({"all_passed": True}) == "pass"

    def test_decide_after_eval_fail(self):
        assert decide_after_eval({"all_passed": False}) == "fail"

    def test_decide_after_log_retry(self):
        state = {"attempt": 1, "max_retries": 2}
        assert decide_after_log(state) == "retry"

    def test_decide_after_log_give_up_at_limit(self):
        # attempt == max_retries + 1 means budget exhausted
        state = {"attempt": 3, "max_retries": 2}
        assert decide_after_log(state) == "give_up"

    def test_decide_after_log_give_up_zero_retries(self):
        state = {"attempt": 1, "max_retries": 0}
        assert decide_after_log(state) == "give_up"

    def test_decide_after_log_give_up_beyond_limit(self):
        state = {"attempt": 10, "max_retries": 2}
        assert decide_after_log(state) == "give_up"


# ---------------------------------------------------------------------------
# Node finalize tests
# ---------------------------------------------------------------------------

class TestFinalizeNodes:
    def test_finalize_pass_sets_shipped(self):
        result = node_finalize_pass({})
        assert result["final_status"] == "shipped"

    def test_finalize_giveup_sets_failed(self):
        result = node_finalize_giveup({})
        assert result["final_status"] == "failed_after_max_retries"

    def test_log_rejection_accumulates(self):
        state = {
            "attempt": 1,
            "check_results": [
                {"name": "beginner_friendly_language", "passed": False, "reason": "too hard"},
                {"name": "accurate_grounded", "passed": True, "reason": "ok"},
            ],
            "rejection_log": [],
        }
        result = node_log_rejection(state)
        assert len(result["rejection_log"]) == 1
        assert "beginner_friendly_language" in result["rejection_log"][0]["failed_checks"]
        assert "accurate_grounded" not in result["rejection_log"][0]["failed_checks"]

    def test_log_rejection_appends_to_existing(self):
        existing = [{"attempt": 1, "failed_checks": ["x"], "reasons": {"x": "bad"}}]
        state = {
            "attempt": 2,
            "check_results": [
                {"name": "coherent_flow", "passed": False, "reason": "disjointed"},
            ],
            "rejection_log": existing,
        }
        result = node_log_rejection(state)
        assert len(result["rejection_log"]) == 2
        assert result["rejection_log"][0]["attempt"] == 1


# ---------------------------------------------------------------------------
# End-to-end graph integration (mocked LLM — no API required)
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    """
    Full run_pipeline integration tests.

    Patches both FAISS retrieval (src.graph.retrieve) and LLM chat calls
    (src.graph.chat for generation, src.rubric.chat for evaluation).
    Uses tmp_path to redirect outputs so tests are hermetic.
    """

    def _run_with_mocks(
        self,
        tmp_path: Path,
        chat_gen_return,
        chat_eval_return,
        retrieve_return=None,
        max_retries: int = 2,
    ):
        if retrieve_return is None:
            retrieve_return = [
                {"title": "Chunk", "content": "content", "score": 0.8, "source": "ref.md"}
            ]

        with patch("src.graph.retrieve", return_value=retrieve_return), \
             patch("src.graph.format_retrieved_context", return_value="ctx"), \
             patch("src.graph.chat", return_value=chat_gen_return), \
             patch("src.rubric.chat", **({
                 "side_effect": chat_eval_return
             } if isinstance(chat_eval_return, list) else {
                 "return_value": chat_eval_return
             })), \
             patch("src.graph.OUTPUT_DIR", tmp_path / "output"), \
             patch("src.graph.LOG_DIR", tmp_path / "logs"):
            from src.graph import run_pipeline
            return run_pipeline("Introduction to RAG", max_retries=max_retries)

    def test_pipeline_ships_on_first_try(self, tmp_path):
        """Pipeline ships without retry when lesson passes all checks on attempt 1."""
        final = self._run_with_mocks(
            tmp_path,
            chat_gen_return=_SIMPLE_GOOD_LESSON,
            chat_eval_return=_good_judgment_json(),
        )
        assert final["final_status"] == "shipped"
        assert final["attempt"] == 1

    def test_pipeline_retries_and_ships(self, tmp_path):
        """Pipeline retries on first failure, then ships on second attempt."""
        final = self._run_with_mocks(
            tmp_path,
            chat_gen_return=_SIMPLE_GOOD_LESSON,
            chat_eval_return=[_failing_judgment_json(), _good_judgment_json()],
        )
        assert final["final_status"] == "shipped"
        assert final["attempt"] == 2
        assert len(final["rejection_log"]) == 1

    def test_pipeline_gives_up_after_max_retries(self, tmp_path):
        """Pipeline gives up when all attempts (1 + max_retries) fail."""
        final = self._run_with_mocks(
            tmp_path,
            chat_gen_return=_SIMPLE_GOOD_LESSON,
            # Always return failing judgment
            chat_eval_return=[_failing_judgment_json()] * 10,
            max_retries=1,
        )
        assert final["final_status"] == "failed_after_max_retries"
        assert final["attempt"] == 2   # 1 initial + 1 retry = 2 attempts total

    def test_rejection_log_records_all_failures(self, tmp_path):
        """Rejection log has one entry per failed attempt."""
        final = self._run_with_mocks(
            tmp_path,
            chat_gen_return=_SIMPLE_GOOD_LESSON,
            chat_eval_return=[_failing_judgment_json()] * 10,
            max_retries=2,
        )
        # 3 total attempts, all failed → 3 rejection log entries
        assert len(final["rejection_log"]) == 3

    def test_output_files_created(self, tmp_path):
        """node_save writes lesson .md and rejection_log .json files."""
        final = self._run_with_mocks(
            tmp_path,
            chat_gen_return=_SIMPLE_GOOD_LESSON,
            chat_eval_return=_good_judgment_json(),
        )
        output_dir = tmp_path / "output"
        lesson_files = list(output_dir.glob("*.md"))
        assert len(lesson_files) == 1
        assert _SIMPLE_GOOD_LESSON[:30] in lesson_files[0].read_text(encoding="utf-8")

    def test_pipeline_zero_chunks(self, tmp_path):
        final = self._run_with_mocks(
            tmp_path,
            chat_gen_return=_SIMPLE_GOOD_LESSON,
            chat_eval_return=_good_judgment_json(),
            retrieve_return=[],
        )
        assert final["final_status"] == "system_error"
        assert final["system_error_stage"] == "retrieval"

    def test_pipeline_generation_api_error(self, tmp_path):
        with patch("src.graph.retrieve", return_value=[{"title":"c","content":"c","score":0.8,"source":"s"}]), \
             patch("src.graph.format_retrieved_context", return_value="ctx"), \
             patch("src.graph.chat", side_effect=RuntimeError("Gen failed")), \
             patch("src.graph.OUTPUT_DIR", tmp_path / "output"), \
             patch("src.graph.LOG_DIR", tmp_path / "logs"):
            from src.graph import run_pipeline
            final = run_pipeline("topic")
            assert final["final_status"] == "system_error"
            assert final["system_error_stage"] == "generation"

    def test_pipeline_evaluation_api_error(self, tmp_path):
        final = self._run_with_mocks(
            tmp_path,
            chat_gen_return=_SIMPLE_GOOD_LESSON,
            chat_eval_return="{ malformed completely }",
        )
        assert final["final_status"] == "system_error"
        assert final["system_error_stage"] == "evaluation"
        assert final["attempt"] == 1
        assert len(final["rejection_log"]) == 0

