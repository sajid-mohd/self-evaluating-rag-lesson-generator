"""
Tests for the deterministic rubric checks.

These run entirely in Python — no API key, no network, sub-second execution.
That's the point: the deterministic checks are cheap, reproducible, and
testable without any external dependency.
"""

import pytest
from src.rubric import (
    check_beginner_friendly,
    check_no_unexplained_jargon,
    check_covers_key_points,
    run_deterministic_checks,
    _term_is_defined_nearby,
)


# ---------------------------------------------------------------------------
# check_no_unexplained_jargon
# ---------------------------------------------------------------------------

class TestNoUnexplainedJargon:
    def test_undefined_jargon_fails(self):
        """A lesson that drops 'embedding' and 'chunk' with no definition must fail."""
        lesson = (
            "RAG uses embeddings to retrieve chunks from a vector database "
            "before passing them to an LLM."
        )
        result = check_no_unexplained_jargon(lesson)
        assert not result["passed"]
        # The reason should name at least one undefined term
        assert any(
            term in result["reason"].lower()
            for term in ["embedding", "chunk", "vector", "llm"]
        )

    def test_defined_jargon_passes(self):
        """A lesson that defines every jargon term inline must pass."""
        lesson = (
            "An embedding is a list of numbers that represents the meaning of a piece of text. "
            "RAG uses these embeddings to find the most relevant chunks — small pieces of a "
            "document — inside a vector database, which is a special store built to find "
            "similar groups of numbers quickly. "
            "An LLM (Large Language Model) is the AI that reads those chunks and writes the answer. "
            "Retrieval is the step where the system searches for the right chunks. "
            "A token is a small piece of text, like a word or part of a word, that the LLM reads. "
            "Hallucination happens when the AI generates something that sounds right but is not true."
        )
        result = check_no_unexplained_jargon(lesson)
        assert result["passed"], f"Expected pass but got: {result['reason']}"

    def test_term_not_present_is_not_flagged(self):
        """A term that doesn't appear in the lesson at all should not be flagged."""
        lesson = "This lesson explains what RAG is and why it matters."
        result = check_no_unexplained_jargon(lesson)
        # No jargon terms used → nothing to flag
        assert result["passed"]

    def test_normal_english_word_not_flagged(self):
        """Normal English words should not be flagged unless they are in the exact jargon list."""
        lesson = "This is a computer. The sky is blue. Water is wet."
        result = check_no_unexplained_jargon(lesson)
        assert result["passed"]

    def test_jargon_defined_too_far_away(self):
        """Jargon defined too far away (outside the 20-word heuristic window) should fail."""
        lesson = (
            "An embedding is really important. "
            + " ".join(["padding"] * 30) +
            " That means it is a list of numbers representing meaning."
        )
        result = check_no_unexplained_jargon(lesson)
        assert not result["passed"]

    def test_jargon_as_adjective_fails_if_undefined(self):
        """Jargon used as an adjective or noun indiscriminately should still be caught."""
        lesson = "We perform a vector search across the dataset."
        result = check_no_unexplained_jargon(lesson)
        assert not result["passed"]
        assert "vector" in result["reason"].lower()# ---------------------------------------------------------------------------
# _term_is_defined_nearby (unit-tests the helper directly)
# ---------------------------------------------------------------------------

class TestTermIsDefinedNearby:
    def test_is_a_pattern_matches(self):
        text = "An embedding is a list of numbers that captures meaning."
        assert _term_is_defined_nearby(text, "embedding")

    def test_means_pattern_matches(self):
        text = "A chunk means a small piece of a larger document."
        assert _term_is_defined_nearby(text, "chunk")

    def test_parenthetical_matches(self):
        text = "An LLM (Large Language Model) reads the retrieved text."
        assert _term_is_defined_nearby(text, "LLM")

    def test_no_definition_returns_false(self):
        text = "The system uses embeddings to find similar documents."
        assert not _term_is_defined_nearby(text, "embedding")


# ---------------------------------------------------------------------------
# check_beginner_friendly
# ---------------------------------------------------------------------------

class TestBeginnerFriendly:
    def test_simple_text_passes(self):
        """Short, everyday sentences should score well above 55."""
        lesson = (
            "RAG helps an AI answer questions better. "
            "It works by first finding useful notes. "
            "Then it reads those notes and writes an answer. "
            "Think of it like looking things up before you speak. "
            "This way the AI does not make up wrong facts. "
            "It gives you a more accurate and honest reply."
        )
        result = check_beginner_friendly(lesson)
        assert result["passed"], f"Expected pass but got: {result['reason']}"

    def test_complex_academic_text_fails(self):
        """Dense academic prose should score below 55."""
        lesson = (
            "The retrieval-augmented generation paradigm constitutes an architectural "
            "innovation wherein parametric knowledge representations are supplemented "
            "by non-parametric, dynamically retrieved contextual embeddings, thereby "
            "ameliorating hallucination propensity through epistemic grounding. "
            "Semantic similarity computations executed via approximate nearest-neighbour "
            "algorithms against high-dimensional vectorised corpora facilitate "
            "discriminative chunk selection prior to autoregressive generation."
        )
        result = check_beginner_friendly(lesson)
        assert not result["passed"], "Expected fail for dense academic text"


# ---------------------------------------------------------------------------
# check_covers_key_points
# ---------------------------------------------------------------------------

class TestCoversKeyPoints:
    FULL_LESSON = (
        "RAG stands for Retrieval-Augmented Generation. "
        "An embedding is a list of numbers that represents text meaning. "
        "These embeddings are stored in a vector database — a database built to "
        "find similar number-groups quickly. "
        "Retrieval is the step where the system searches for the right documents. "
        "Without RAG, an AI can hallucinate — meaning it makes up facts that sound "
        "real but are wrong. "
        "For example, a customer-support bot can look up the latest help article "
        "and use it to give an accurate answer."
    )

    def test_full_coverage_passes(self):
        result = check_covers_key_points(self.FULL_LESSON, "RAG")
        assert result["passed"], f"Expected pass but got: {result['reason']}"

    def test_missing_example_fails(self):
        lesson_no_example = (
            "RAG uses embeddings and a vector database. "
            "Retrieval finds relevant chunks. "
            "Hallucination is when the model makes things up."
        )
        result = check_covers_key_points(lesson_no_example, "RAG")
        assert not result["passed"]
        assert "example" in result["reason"].lower()

    def test_missing_hallucination_mention_fails(self):
        lesson = (
            "RAG uses embeddings to retrieve chunks from a vector database. "
            "For example, imagine searching a library for books on a topic."
        )
        result = check_covers_key_points(lesson, "RAG")
        assert not result["passed"]
        assert "hallucination" in result["reason"].lower()


# ---------------------------------------------------------------------------
# run_deterministic_checks (integration of the three)
# ---------------------------------------------------------------------------

class TestRunDeterministicChecks:
    def test_returns_three_results(self):
        results = run_deterministic_checks("Some lesson text.", "RAG")
        assert len(results) == 3

    def test_result_shape(self):
        results = run_deterministic_checks("Some lesson text.", "RAG")
        for r in results:
            assert "name" in r
            assert "passed" in r
            assert "reason" in r
            assert isinstance(r["passed"], bool)
            assert isinstance(r["reason"], str)
            assert len(r["reason"]) > 0


from unittest.mock import patch
from src.rubric import run_llm_judge

class TestRunLLMJudge:
    @patch("src.rubric.chat")
    def test_valid_json(self, mock_chat):
        mock_chat.return_value = '{"accurate_grounded": {"passed": true, "reason": "Yes", "evidence": "Doc"}, "teaches_by_example": {"passed": true, "reason": "Yes", "evidence": "Eg"}, "coherent_flow": {"passed": true, "reason": "Yes", "evidence": "Flow"}}'
        res, calls = run_llm_judge("L", "R", "mock")
        assert calls == 1
        assert len(res) == 3
        assert all(r["passed"] and not r.get("error") for r in res)

    @patch("src.rubric.chat")
    def test_markdown_json(self, mock_chat):
        mock_chat.return_value = '```json\n{"accurate_grounded": {"passed": false, "reason": "No", "evidence": "Doc"}, "teaches_by_example": {"passed": false, "reason": "No", "evidence": "Eg"}, "coherent_flow": {"passed": false, "reason": "No", "evidence": "Flow"}}\n```'
        res, calls = run_llm_judge("L", "R", "mock")
        assert calls == 1
        assert len(res) == 3
        assert not any(r["passed"] for r in res)
        assert not any(r.get("error") for r in res)

    @patch("src.rubric.chat")
    def test_malformed_json_retries_then_fails(self, mock_chat):
        mock_chat.return_value = '{ bad json }'
        res, calls = run_llm_judge("L", "R", "mock", max_retries=2)
        assert calls == 2
        assert all(r.get("error") for r in res)
        assert all(not r["passed"] for r in res)

    @patch('src.rubric.chat')
    def test_empty_response(self, mock_chat):
        mock_chat.return_value = ""
        res, calls = run_llm_judge("L", "R", "mock", max_retries=2)
        assert calls == 2
        assert all(r.get("error") for r in res)

    @patch('src.rubric.chat')
    def test_api_runtime_error(self, mock_chat):
        mock_chat.side_effect = RuntimeError("Network timeout")
        import pytest
        with pytest.raises(RuntimeError):
            run_llm_judge("L", "R", "mock", max_retries=2)
