"""LLM token usage and cost per run and node (in memory), for report.json.

graph._wrap sets CURRENT_NODE = (run_id, node) while a node runs, so the LLM helpers can record
usage without every node passing its name around.
"""

from collections import defaultdict
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

# USD per 1M tokens (input, output). Gemini 2.5 Flash paid-tier list price; the free tier is $0.
PRICES_PER_M: dict[str, tuple[float, float]] = {"gemini-2.5-flash": (0.30, 2.50)}

CURRENT_NODE: ContextVar[tuple[str, str] | None] = ContextVar("current_node", default=None)


@dataclass
class UsageEntry:
    node: str
    model: str
    input_tokens: int
    output_tokens: int

    @property
    def cost_usd(self) -> float:
        price_in, price_out = PRICES_PER_M.get(self.model, (0.0, 0.0))
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000


class UsageTracker:
    def __init__(self) -> None:
        self._entries: dict[str, list[UsageEntry]] = defaultdict(list)

    def record(self, model: str, message: Any) -> None:
        """Record a model reply's `usage_metadata` for the node that is running now."""
        where = CURRENT_NODE.get()
        usage = getattr(message, "usage_metadata", None)
        if where is None or not usage:
            return
        run_id, node = where
        self._entries[run_id].append(
            UsageEntry(node, model, usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        )

    def report(self, run_id: str) -> dict[str, Any]:
        """{"by_node": {node: {calls, input_tokens, output_tokens, cost_usd}}, totals...}"""
        by_node: dict[str, dict[str, Any]] = {}
        for e in self._entries.get(run_id, []):
            row = by_node.setdefault(
                e.node, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            )
            row["calls"] += 1
            row["input_tokens"] += e.input_tokens
            row["output_tokens"] += e.output_tokens
            row["cost_usd"] += e.cost_usd
        for row in by_node.values():
            row["cost_usd"] = round(row["cost_usd"], 6)
        return {
            "by_node": by_node,
            "llm_calls": sum(r["calls"] for r in by_node.values()),
            "input_tokens": sum(r["input_tokens"] for r in by_node.values()),
            "output_tokens": sum(r["output_tokens"] for r in by_node.values()),
            "total_cost_usd": round(sum(r["cost_usd"] for r in by_node.values()), 6),
        }
