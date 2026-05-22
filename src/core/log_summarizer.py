"""Summarize token usage from a KnowledgeSynth JSONL run log.

Usage:
  python -m src.core.log_summarizer logs/run_20260522_194747.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(path: Path) -> dict:
    events: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))

    llm_calls = [e for e in events if e.get("event") == "llm_call"]

    by_agent: dict[str, dict[str, int]] = defaultdict(
        lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "elapsed_ms": 0}
    )

    for call in llm_calls:
        agent = call.get("llm", "unknown")
        by_agent[agent]["calls"] += 1
        by_agent[agent]["prompt_tokens"] += call.get("prompt_tokens", 0)
        by_agent[agent]["completion_tokens"] += call.get("completion_tokens", 0)
        by_agent[agent]["total_tokens"] += call.get("prompt_tokens", 0) + call.get("completion_tokens", 0)
        by_agent[agent]["elapsed_ms"] += call.get("elapsed_ms", 0)

    total_calls = sum(a["calls"] for a in by_agent.values())
    total_prompt = sum(a["prompt_tokens"] for a in by_agent.values())
    total_completion = sum(a["completion_tokens"] for a in by_agent.values())
    total_tokens = total_prompt + total_completion
    total_elapsed = sum(a["elapsed_ms"] for a in by_agent.values())

    return {
        "file": str(path),
        "total_events": len(events),
        "total_llm_calls": total_calls,
        "by_agent": dict(by_agent),
        "totals": {
            "calls": total_calls,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "elapsed_ms": total_elapsed,
        },
    }


def _print_summary(result: dict) -> None:
    print(f"\n{'='*60}")
    print(f"  Run Log Summary: {result['file']}")
    print(f"{'='*60}")
    print(f"  Events: {result['total_events']}  |  LLM calls: {result['total_llm_calls']}")
    print()

    agents = result.get("by_agent", {})
    if not agents:
        print("  (no LLM calls found)")
        return

    header = f"  {'Agent':<22} {'Calls':>5} {'Prompt':>10} {'Completion':>12} {'Total':>10} {'Time':>10}"
    print(header)
    print(f"  {'-'*22} {'-'*5} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")

    for name, stats in sorted(agents.items()):
        ms = stats["elapsed_ms"]
        time_str = f"{ms:.0f}ms" if ms < 1000 else f"{ms/1000:.2f}s"
        print(
            f"  {name:<22}"
            f" {stats['calls']:>5}"
            f" {stats['prompt_tokens']:>10,}"
            f" {stats['completion_tokens']:>12,}"
            f" {stats['total_tokens']:>10,}"
            f" {time_str:>10}"
        )

    t = result["totals"]
    total_ms = t["elapsed_ms"]
    total_time_str = f"{total_ms:.0f}ms" if total_ms < 1000 else f"{total_ms/1000:.2f}s"
    print(f"  {'-'*22} {'-'*5} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")
    print(
        f"  {'TOTAL':<22}"
        f" {t['calls']:>5}"
        f" {t['prompt_tokens']:>10,}"
        f" {t['completion_tokens']:>12,}"
        f" {t['total_tokens']:>10,}"
        f" {total_time_str:>10}"
    )
    print(f"\n  {'='*60}")
    print(f"  Estimated cost (GPT-4o pricing):")
    print(f"    Prompt:   ${t['prompt_tokens'] * 2.5 / 1_000_000:.5f}")
    print(f"    Completion: ${t['completion_tokens'] * 10 / 1_000_000:.5f}")
    print(f"    Total:    ${(t['prompt_tokens'] * 2.5 + t['completion_tokens'] * 10) / 1_000_000:.5f}")
    print(f"{'='*60}\n")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m src.core.log_summarizer <path-to-run-log.jsonl>")
        sys.exit(1)

    path = Path(sys.argv[1])
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)

    result = summarize(path)
    _print_summary(result)


if __name__ == "__main__":
    main()
