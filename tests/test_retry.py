"""
Tests for the retry logic and memory module.

All tests here are purely in-process — no API key, no file I/O (memory tests
use a temporary directory), no LangGraph invocation.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.memory import record_run, get_adaptive_guidance, get_memory_summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_memory_path(tmp_path: Path) -> Path:
    """Return a logs/memory.json path inside a temp directory."""
    logs = tmp_path / "logs"
    logs.mkdir()
    return logs / "memory.json"


# ---------------------------------------------------------------------------
# record_run + get_adaptive_guidance
# ---------------------------------------------------------------------------

class TestMemory:
    def test_record_run_creates_file(self, tmp_path):
        mem_path = _make_memory_path(tmp_path)
        with patch("src.memory.MEMORY_PATH", mem_path):
            record_run("RAG", 1, "shipped", [])
        assert mem_path.exists()
        data = json.loads(mem_path.read_text())
        assert len(data["runs"]) == 1
        assert data["runs"][0]["topic"] == "RAG"
        assert data["runs"][0]["attempts"] == 1

    def test_multiple_runs_accumulate(self, tmp_path):
        mem_path = _make_memory_path(tmp_path)
        with patch("src.memory.MEMORY_PATH", mem_path):
            record_run("RAG", 2, "shipped", [["no_unexplained_jargon"]])
            record_run("RAG", 3, "failed_after_max_retries", [["no_unexplained_jargon"], ["beginner_friendly_language"]])
        data = json.loads(mem_path.read_text())
        assert len(data["runs"]) == 2

    def test_no_guidance_when_no_history(self, tmp_path):
        mem_path = _make_memory_path(tmp_path)
        with patch("src.memory.MEMORY_PATH", mem_path):
            guidance = get_adaptive_guidance("RAG")
        assert guidance == ""

    def test_guidance_surfaces_frequent_failures(self, tmp_path):
        """A check that fails on ≥25% of attempts should appear in guidance."""
        mem_path = _make_memory_path(tmp_path)
        with patch("src.memory.MEMORY_PATH", mem_path):
            # Record 4 runs, each with the same failure — 100% failure rate
            for _ in range(4):
                record_run("RAG", 2, "shipped", [["no_unexplained_jargon"]])
            guidance = get_adaptive_guidance("RAG")
        assert "no_unexplained_jargon" in guidance

    def test_guidance_suppresses_rare_failures(self, tmp_path):
        """A check that fails on <25% of attempts should NOT appear in guidance."""
        mem_path = _make_memory_path(tmp_path)
        with patch("src.memory.MEMORY_PATH", mem_path):
            # 1 failure out of 10 attempts = 10% — below the 25% threshold
            record_run("RAG", 2, "shipped", [["no_unexplained_jargon"]])
            for _ in range(9):
                record_run("RAG", 1, "shipped", [])
            guidance = get_adaptive_guidance("RAG")
        assert "no_unexplained_jargon" not in guidance

    def test_get_memory_summary_no_history(self, tmp_path):
        mem_path = _make_memory_path(tmp_path)
        with patch("src.memory.MEMORY_PATH", mem_path):
            summary = get_memory_summary()
        assert "No previous runs" in summary

    def test_get_memory_summary_with_history(self, tmp_path):
        mem_path = _make_memory_path(tmp_path)
        with patch("src.memory.MEMORY_PATH", mem_path):
            record_run("RAG", 1, "shipped", [])
            record_run("RAG", 2, "failed_after_max_retries", [["covers_key_points"]])
            summary = get_memory_summary()
        assert "2" in summary  # total runs
        assert "1" in summary  # shipped cleanly


# ---------------------------------------------------------------------------
# Retry routing logic (pure Python, no LangGraph)
# ---------------------------------------------------------------------------

class TestRetryRouting:
    """
    Test the routing decision that decides whether to retry or give up.
    We test the logic directly rather than invoking the full graph, so
    there's no API dependency.
    """

    def _decide(self, attempt: int, max_retries: int) -> str:
        """Mirror of decide_after_log in graph.py."""
        if attempt >= max_retries + 1:
            return "give_up"
        return "retry"

    def test_first_failure_retries(self):
        assert self._decide(attempt=1, max_retries=2) == "retry"

    def test_second_failure_retries(self):
        assert self._decide(attempt=2, max_retries=2) == "retry"

    def test_third_failure_gives_up(self):
        """With max_retries=2 we allow attempts 1, 2, 3 — attempt 3 is the limit."""
        assert self._decide(attempt=3, max_retries=2) == "give_up"

    def test_zero_retries_gives_up_immediately(self):
        """max_retries=0 means the first attempt is the only attempt."""
        assert self._decide(attempt=1, max_retries=0) == "give_up"

    def test_high_max_retries(self):
        assert self._decide(attempt=5, max_retries=10) == "retry"
        assert self._decide(attempt=11, max_retries=10) == "give_up"
