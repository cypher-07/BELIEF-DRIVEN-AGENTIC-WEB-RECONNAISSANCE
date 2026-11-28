"""
metrics.py
==========
Emits metrics.json at the end of every scan.
Captures all data needed for the Track D comparison experiment:
  - Coverage and accuracy vs ground truth
  - Tools executed, skipped, order
  - Time, tokens, cost
  - EIG scores at each decision step (Belief-Driven only)
  - Belief trajectory (uncertainty per variable over time)
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional


class ScanMetrics:
    """
    Collects and emits metrics for one scan run.
    Instantiate at start of scan, call record_* methods during,
    call save() at the end.
    """

    def __init__(self,
                 target: str,
                 policy: str,          # "sequential" | "llm_driven" | "belief_driven"
                 tool_pool_size: int = 22):

        self.target         = target
        self.policy         = policy
        self.tool_pool_size = tool_pool_size
        self.start_time     = time.time()
        self.start_dt       = datetime.now().isoformat()

        # Tool execution log
        self.tool_log: list[dict] = []

        # EIG scores at each step (belief-driven only)
        # [{step: int, scores: {tool_id: float}, selected: str}]
        self.eig_log: list[dict] = []

        # Belief trajectory (uncertainty per variable after each tool)
        # [{step: int, tool: str, uncertainties: {var: float}, coverage: float}]
        self.belief_trajectory: list[dict] = []

        # Final resolved configuration
        self.resolved_config: dict[str, Optional[str]] = {}

        # Accuracy vs ground truth (filled by caller after manual verification)
        self.ground_truth: dict[str, str]  = {}
        self.tp: int = 0
        self.fp: int = 0
        self.fn: int = 0

        # LLM usage
        self.total_tokens: int   = 0
        self.total_cost_usd: float = 0.0

    # ── Recording methods ─────────────────────────────────────────────────────

    def record_tool(self,
                    step: int,
                    tool_id: str,
                    tool_name: str,
                    success: bool,
                    duration_s: float,
                    tokens_used: int = 0,
                    cost_usd: float = 0.0,
                    observations: Optional[dict] = None):
        """Record one tool execution."""
        self.tool_log.append({
            "step":         step,
            "tool_id":      tool_id,
            "tool_name":    tool_name,
            "success":      success,
            "duration_s":   round(duration_s, 2),
            "tokens":       tokens_used,
            "cost_usd":     round(cost_usd, 6),
            "observations": observations or {},
        })
        self.total_tokens   += tokens_used
        self.total_cost_usd += cost_usd

    def record_eig_scores(self,
                          step: int,
                          scores: dict[str, float],
                          selected: str):
        """Record EIG/cost scores at a decision step (belief-driven only)."""
        self.eig_log.append({
            "step":     step,
            "scores":   {k: round(v, 6) for k, v in scores.items()},
            "selected": selected,
        })

    def record_belief_state(self,
                            step: int,
                            tool_id: str,
                            uncertainties: dict[str, float],
                            coverage: float):
        """Record belief state snapshot after a tool execution."""
        self.belief_trajectory.append({
            "step":          step,
            "tool_id":       tool_id,
            "uncertainties": {k: round(v, 4) for k, v in uncertainties.items()},
            "coverage":      round(coverage, 4),
        })

    def set_resolved_config(self, resolved: dict[str, Optional[str]]):
        """Set the final resolved configuration."""
        self.resolved_config = resolved

    def set_ground_truth(self, ground_truth: dict[str, str]):
        """
        Set the manually verified ground truth and compute TP/FP/FN.
        TP: variable resolved correctly
        FP: variable resolved but wrong value
        FN: variable in ground truth but not resolved
        """
        self.ground_truth = ground_truth
        self.tp = self.fp = self.fn = 0

        for var, true_val in ground_truth.items():
            resolved_val = self.resolved_config.get(var)
            if resolved_val is None:
                self.fn += 1
            elif resolved_val == true_val:
                self.tp += 1
            else:
                self.fp += 1

    # ── Derived metrics ───────────────────────────────────────────────────────

    @property
    def elapsed_s(self) -> float:
        return round(time.time() - self.start_time, 2)

    @property
    def tools_run(self) -> int:
        return len(self.tool_log)

    @property
    def tools_skipped(self) -> int:
        return self.tool_pool_size - self.tools_run

    @property
    def coverage(self) -> float:
        """Fraction of variables resolved (regardless of correctness)."""
        resolved = sum(1 for v in self.resolved_config.values() if v is not None)
        return round(resolved / 12, 4) if 12 > 0 else 0.0

    @property
    def accuracy(self) -> float:
        """TP / (TP + FP) — precision of resolved variables."""
        denom = self.tp + self.fp
        return round(self.tp / denom, 4) if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN) — recall over ground truth."""
        denom = self.tp + self.fn
        return round(self.tp / denom, 4) if denom > 0 else 0.0

    @property
    def tool_order(self) -> list[str]:
        return [t["tool_id"] for t in self.tool_log]

    # ── Save ──────────────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "meta": {
                "target":         self.target,
                "policy":         self.policy,
                "scan_start":     self.start_dt,
                "scan_end":       datetime.now().isoformat(),
                "elapsed_s":      self.elapsed_s,
                "tool_pool_size": self.tool_pool_size,
            },
            "summary": {
                "tools_run":      self.tools_run,
                "tools_skipped":  self.tools_skipped,
                "tool_order":     self.tool_order,
                "coverage":       self.coverage,
                "accuracy":       self.accuracy,
                "recall":         self.recall,
                "tp":             self.tp,
                "fp":             self.fp,
                "fn":             self.fn,
                "total_tokens":   self.total_tokens,
                "total_cost_usd": round(self.total_cost_usd, 6),
            },
            "resolved_config":    self.resolved_config,
            "ground_truth":       self.ground_truth,
            "tool_log":           self.tool_log,
            "eig_log":            self.eig_log,
            "belief_trajectory":  self.belief_trajectory,
        }

    def save(self, output_dir: str = ".") -> str:
        """Save metrics to metrics.json in output_dir."""
        path = Path(output_dir) / "metrics.json"
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return str(path)

    def print_summary(self):
        """Print a concise summary to stdout."""
        print("\n" + "="*60)
        print(f"SCAN METRICS  [{self.policy.upper()}]  {self.target}")
        print("="*60)
        print(f"  Tools run      : {self.tools_run} / {self.tool_pool_size}")
        print(f"  Tools skipped  : {self.tools_skipped}")
        print(f"  Coverage       : {self.coverage:.1%}")
        if self.ground_truth:
            print(f"  Accuracy       : {self.accuracy:.1%}  "
                  f"(TP={self.tp} FP={self.fp} FN={self.fn})")
        print(f"  Elapsed        : {self.elapsed_s}s")
        print(f"  Tokens         : {self.total_tokens:,}")
        print(f"  Cost           : ${self.total_cost_usd:.4f}")
        print(f"  Tool order     : {' → '.join(self.tool_order) or '(none)'}")
        print("="*60)
