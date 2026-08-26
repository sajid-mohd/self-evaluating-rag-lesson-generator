"""
Persistent, cross-run memory.

This is what makes the system "self-evolving" rather than just running an
isolated generate-evaluate-retry loop once and forgetting everything. Every
run appends its outcome to a JSON store. Before generating a new lesson, the
system reads the accumulated history and turns repeated failure patterns
into a short guidance string that gets injected into the generation prompt.

Deliberately kept as a flat JSON file rather than a database: for the scope
of this assessment (single-machine, single-user, tens to hundreds of runs)
a database adds operational complexity without adding capability. The
storage format (a list of run records) would map directly onto a SQLite
table if this needed to scale to concurrent writers.
"""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

# Use pathlib so the path is correct regardless of the working directory
# the script is launched from.
MEMORY_PATH = Path(__file__).parent.parent / "logs" / "memory.json"


def _load() -> Dict:
    if not MEMORY_PATH.exists():
        return {"runs": []}
    try:
        return json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"\n  ⚠ MEMORY_FAILURE: Corrupt memory file ({e}). Starting fresh.")
        return {"runs": []}


def _save(data: Dict) -> None:
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEMORY_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def record_run(
    topic: str,
    attempts: int,
    final_status: str,
    failed_checks_by_attempt: List[List[str]],
    failure_types: List[str] = None
) -> None:
    """Append this run's outcome to persistent memory."""
    data = _load()
    data["runs"].append(
        {
            "topic": topic,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "attempts": attempts,
            "final_status": final_status,
            "failed_checks_by_attempt": failed_checks_by_attempt,
            "failure_types": failure_types or [],
        }
    )
    _save(data)


def get_adaptive_guidance(topic: str, lookback: int = 20) -> str:
    """
    Turn recent history into a short instruction block for the generation
    prompt. Looks at the most recent `lookback` runs across all topics (not
    just this one) since failure patterns like "jargon left undefined" are
    generally about writing style, not topic-specific.

    Only surfaces a check if it has failed on 25%+ of recent attempts —
    evidence-based evolution rather than overreacting to a single failure.
    """
    data = _load()
    recent_runs = data["runs"][-lookback:]
    if not recent_runs:
        return ""

    failure_counter: Counter = Counter()
    total_attempts = 0
    for run in recent_runs:
        # Count every generation attempt, including clean passes — otherwise
        # the denominator only includes failed attempts and the rate is
        # inflated (1 failure in 10 runs would look like 100% instead of 10%).
        total_attempts += run.get("attempts", 0)
        for attempt_failures in run["failed_checks_by_attempt"]:
            for check_name in attempt_failures:
                failure_counter[check_name] += 1

    if not failure_counter or total_attempts == 0:
        return ""

    lines = []
    for check_name, count in failure_counter.most_common(3):
        rate = count / total_attempts
        if rate >= 0.25:
            lines.append(
                f"- '{check_name}' has failed on {count} of the last "
                f"{total_attempts} attempts ({rate:.0%}). Pay extra attention "
                f"to this before writing."
            )

    if not lines:
        return ""

    return (
        "Guidance from past runs (learned from repeated evaluator failures):\n"
        + "\n".join(lines)
    )


def get_memory_summary() -> str:
    """Return a human-readable summary of accumulated run history (for CLI display)."""
    data = _load()
    runs = data["runs"]
    if not runs:
        return "No previous runs recorded."

    total = len(runs)
    shipped = sum(1 for r in runs if r["final_status"] == "shipped")
    gave_up = total - shipped

    failure_counter: Counter = Counter()
    for run in runs:
        for attempt_failures in run["failed_checks_by_attempt"]:
            for check_name in attempt_failures:
                failure_counter[check_name] += 1

    lines = [
        f"  Total runs recorded : {total}",
        f"  Shipped cleanly     : {shipped}",
        f"  Gave up after retries: {gave_up}",
    ]
    if failure_counter:
        top = failure_counter.most_common(3)
        lines.append("  Most frequent failures:")
        for name, count in top:
            lines.append(f"    {name}: {count}×")
    return "\n".join(lines)
