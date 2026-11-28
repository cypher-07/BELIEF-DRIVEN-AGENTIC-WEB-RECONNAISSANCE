"""
belief_state.py
===============
BeliefState maintains a probability distribution over all 12 observable
configuration variables, updated by tool observations via Bayesian inference.

The belief state B_t = {P_t(C_k) : k=1..12} is a collection of marginal
distributions, one per variable. After each tool execution the distributions
are updated using the observation and the CPTs from the Bayesian network.

Key operations:
  update(variable, value)   -- hard evidence update (tool resolved a variable)
  update_soft(variable, likelihoods) -- soft evidence update (partial signal)
  get_uncertainty(variable) -- normalised entropy in [0, 1]
  is_resolved(variable)     -- True if belief peaked above epsilon
  get_eig_score(tool_id)    -- Expected Information Gain / cost for a tool
"""

import math
from typing import Optional
from bayesian_network import BayesianNetwork, DOMAINS, OBSERVABLE

# ── Tool definitions ──────────────────────────────────────────────────────────
# Coverage matrix M[tool_id] = list of variables the tool informs
# Cost c(tool_id) in abstract units (1 = cheapest passive tool)

TOOL_POOL = {
    "a1_whois":          {"covers": ["C2", "C3"],                    "cost": 1.0},
    "a2_dns_lookup":     {"covers": ["C2", "C3", "C4"],              "cost": 1.0},
    "a3_robots_txt":     {"covers": ["C1", "C11", "C12"],            "cost": 1.0},
    "a4_ssl_check":      {"covers": ["C3", "C8"],                    "cost": 1.0},
    "a5_security_txt":   {"covers": ["C9", "C10"],                   "cost": 1.0},
    "a6_web_dork":       {"covers": ["C1","C3","C5","C7","C9","C11","C12"], "cost": 2.0},
    "a7_wappalyzer":     {"covers": ["C1", "C3", "C5", "C6"],        "cost": 2.0},
    "a8_favup":          {"covers": ["C2", "C3"],                    "cost": 2.0},
    "a9_subfinder":      {"covers": ["C2", "C3"],                    "cost": 2.0},
    "a10_httpx":         {"covers": ["C1","C3","C4","C5","C6","C10"],"cost": 2.0},
    "a11_nmap_quick":    {"covers": ["C3", "C4", "C8"],              "cost": 2.0},
    "a12_wpscan":        {"covers": ["C1", "C11", "C12"],            "cost": 2.0},
    "a13_droopescan":    {"covers": ["C1", "C11"],                   "cost": 2.0},
    "a14_joomscan":      {"covers": ["C1", "C11", "C12"],            "cost": 2.0},
    "a15_cmseek":        {"covers": ["C1"],                          "cost": 2.0},
    "a16_wafw00f":       {"covers": ["C4"],                          "cost": 1.0},
    "a17_oauth_probe":   {"covers": ["C9"],                          "cost": 1.0},
    "a18_nuclei_generic":{"covers": ["C1","C4","C10","C11"],         "cost": 3.0},
    "a19_nuclei_cms":    {"covers": ["C1", "C11", "C12"],            "cost": 2.0},
    "a20_testssl":       {"covers": ["C8", "C10"],                   "cost": 3.0},
    "a21_nmap_full":     {"covers": ["C3","C4","C6","C8"],           "cost": 3.0},
    "a22_ffuf":          {"covers": ["C7", "C11", "C12"],            "cost": 3.0},
}

# Configuration-specific tools that only have non-trivial EIG when
# a conditioning variable is resolved to a specific value
CONDITIONAL_TOOLS = {
    "a12_wpscan":     {"requires": "C1", "values": ["WordPress"]},
    "a13_droopescan": {"requires": "C1", "values": ["Drupal"]},
    "a14_joomscan":   {"requires": "C1", "values": ["Joomla"]},
    "a19_nuclei_cms": {"requires": "C1", "values": ["WordPress", "Joomla", "Drupal"]},
    "a16_wafw00f":    {"requires": "C4", "values": None},   # zero EIG once C4 resolved
    "a17_oauth_probe":{"requires": "C9", "values": None},   # zero EIG once C9 resolved
}

RESOLUTION_THRESHOLD = 0.90   # default: variable resolved when max belief >= 90%

# ── Greedy EIG acquisition (λ=1 linear) ───────────────────────────────────────
# score(a) = EIG(a, B_t) − λ·cost_norm(a), assigning EQUAL weight to one unit of
# expected information gain and one normalized unit of cost (λ=1). The cost is
# normalized to (0, 1] by COST_MAX so a max-cost tool costs exactly one unit.
EIG_COST_LAMBDA   = 1.0        # λ: 1 unit of EIG == 1 normalized unit of cost
COST_MAX          = max(t["cost"] for t in TOOL_POOL.values())   # cost normalizer (= 3.0)
STOPPING_MIN_GAIN = 0.0        # stop when no tool has positive net score (EIG > λ·cost_norm)


class BeliefState:
    """
    Maintains and updates the belief distribution over all 12 configuration
    variables. Provides EIG-based tool selection scores.
    """

    def __init__(self, network: BayesianNetwork):
        self.network  = network
        self.evidence: dict[str, str] = {}   # hard evidence: {var: observed_value}

        # Initialise beliefs from priors (marginal distributions)
        self.beliefs: dict[str, dict[str, float]] = {}
        self._init_beliefs()

        # Track which tools have been executed
        self.executed_tools: set[str] = set()

        # History of (tool_id, observation_dict) for logging
        self.history: list[dict] = []

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_beliefs(self):
        """Compute prior marginals for all observable variables."""
        for var in OBSERVABLE:
            self.beliefs[var] = self.network.compute_marginal(var, {})

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self, variable: str, value: str) -> None:
        """
        Hard evidence update: tool has confirmed variable = value.
        Propagates through the network to update all downstream beliefs.

        Args:
            variable: e.g. "C1"
            value:    e.g. "WordPress"
        """
        if variable not in OBSERVABLE:
            return
        if value not in self.network.domains.get(variable, []):
            return

        self.evidence[variable] = value

        # Recompute all beliefs with updated evidence set
        for var in OBSERVABLE:
            self.beliefs[var] = self.network.compute_marginal(var, self.evidence)

    def update_soft(self, variable: str, likelihoods: dict[str, float]) -> None:
        """
        Soft evidence update: tool observed signals that raise probability
        of some values over others, but did not definitively confirm one value.
        Uses likelihood weighting: new_belief ∝ old_belief × likelihood.

        Args:
            variable:    e.g. "C6"
            likelihoods: {value: likelihood_ratio} e.g. {"PHP": 0.9, "Python": 0.1}
        """
        if variable not in self.beliefs:
            return

        current = self.beliefs[variable]
        updated = {}
        for val in current:
            lk = likelihoods.get(val, 1.0)   # default: no evidence for this value
            updated[val] = current[val] * lk

        # Normalise
        total = sum(updated.values())
        if total > 0:
            self.beliefs[variable] = {k: v / total for k, v in updated.items()}

        # Propagate: recompute downstream variables affected by this
        self._propagate_soft(variable)

    def _propagate_soft(self, updated_var: str):
        """
        After a soft update, recompute beliefs for variables that have
        updated_var as an ancestor. Simple forward pass.
        """
        affected = self._descendants(updated_var)
        for var in OBSERVABLE:
            if var in affected and var != updated_var:
                # Recompute using hard evidence + current soft beliefs
                self.beliefs[var] = self.network.compute_marginal(
                    var, self.evidence
                )

    def _descendants(self, var: str) -> set:
        """Return all descendants of var in the DAG."""
        from bayesian_network import PARENTS
        children_map: dict[str, list] = {v: [] for v in PARENTS}
        for v, parents in PARENTS.items():
            for p in parents:
                if p in children_map:
                    children_map[p].append(v)

        visited = set()
        queue   = [var]
        while queue:
            node = queue.pop()
            for child in children_map.get(node, []):
                if child not in visited:
                    visited.add(child)
                    queue.append(child)
        return visited

    # ── Uncertainty ───────────────────────────────────────────────────────────

    def get_entropy(self, variable: str) -> float:
        """
        Shannon entropy H(C_k) = -Σ p log p.
        Returns 0.0 for unknown variables.
        """
        dist = self.beliefs.get(variable, {})
        h = 0.0
        for p in dist.values():
            if p > 0:
                h -= p * math.log2(p)
        return h

    def get_max_entropy(self, variable: str) -> float:
        """Maximum entropy = log2(|domain|) for uniform distribution."""
        n = len(self.network.domains.get(variable, []))
        return math.log2(n) if n > 1 else 0.0

    def get_uncertainty(self, variable: str) -> float:
        """
        Normalised uncertainty U(C_k) = H(C_k) / H_max(C_k) in [0, 1].
        1.0 = completely uncertain (uniform), 0.0 = fully resolved.
        """
        h_max = self.get_max_entropy(variable)
        if h_max == 0:
            return 0.0
        return self.get_entropy(variable) / h_max

    def get_all_uncertainties(self) -> dict[str, float]:
        """Return normalised uncertainty for all observable variables."""
        return {var: self.get_uncertainty(var) for var in OBSERVABLE}

    # ── Resolution check ──────────────────────────────────────────────────────

    def is_resolved(self, variable: str,
                    epsilon: float = RESOLUTION_THRESHOLD) -> bool:
        """
        True if the most probable value has belief >= epsilon.
        A variable is resolved when we are confident enough to stop
        gathering evidence about it.
        """
        dist = self.beliefs.get(variable, {})
        if not dist:
            return False
        return max(dist.values()) >= epsilon

    def get_resolved_value(self, variable: str,
                           epsilon: float = RESOLUTION_THRESHOLD) -> Optional[str]:
        """
        Return the resolved value if is_resolved, else None.
        """
        if not self.is_resolved(variable, epsilon):
            return None
        dist = self.beliefs[variable]
        return max(dist, key=dist.get)

    def all_resolved(self, epsilon: float = RESOLUTION_THRESHOLD) -> bool:
        """True if all observable variables are resolved."""
        return all(self.is_resolved(var, epsilon) for var in OBSERVABLE)

    def resolved_count(self, epsilon: float = RESOLUTION_THRESHOLD) -> int:
        """Number of resolved variables."""
        return sum(1 for var in OBSERVABLE if self.is_resolved(var, epsilon))

    def coverage(self, epsilon: float = RESOLUTION_THRESHOLD) -> float:
        """Fraction of variables resolved (coverage metric)."""
        return self.resolved_count(epsilon) / len(OBSERVABLE)

    # ── EIG-based tool scoring ────────────────────────────────────────────────

    def get_eig_score(self, tool_id: str,
                      epsilon: float = RESOLUTION_THRESHOLD) -> float:
        """
        Compute the Greedy-EIG acquisition score for tool_id:
          score(a) = EIG(a, B_t) - lambda * cost_norm(a),  lambda = 1
        (equal weight to one unit of EIG and one COST_MAX-normalized unit of cost).

        EIG approximation:
          EIG(a, B_t) = Σ_{k ∈ covers(a)} M_{a,k} × U_t(C_k)
        where M_{a,k} = 1 if tool covers variable C_k, 0 otherwise.
        Variables already resolved contribute 0 (no marginal gain).

        Configuration-specific tools get zero EIG if their conditioning
        variable is not resolved to a triggering value.

        Returns EIG - lambda*(cost / COST_MAX) with lambda=1. Higher = better.
        """
        if tool_id not in TOOL_POOL:
            return 0.0

        tool_info = TOOL_POOL[tool_id]
        covers    = tool_info["covers"]
        cost      = tool_info["cost"]

        # Check configuration-specific tool conditions
        if tool_id in CONDITIONAL_TOOLS:
            cond = CONDITIONAL_TOOLS[tool_id]
            req_var = cond["requires"]
            req_vals = cond["values"]

            if req_vals is None:
                # Zero EIG once the conditioning variable is resolved
                if self.is_resolved(req_var, epsilon):
                    return 0.0
            else:
                # Zero EIG unless conditioning variable resolved to a triggering value
                resolved_val = self.get_resolved_value(req_var, epsilon)
                if resolved_val is None or resolved_val not in req_vals:
                    return 0.0

        # Compute EIG as weighted sum of uncertainty over covered variables
        eig = 0.0
        for var in covers:
            if var not in OBSERVABLE:
                continue
            # Already resolved → zero marginal gain
            if self.is_resolved(var, epsilon):
                continue
            eig += self.get_uncertainty(var)

        # λ=1 linear acquisition: equal weight to one unit of EIG and one
        # normalized unit of cost (cost_norm = cost / COST_MAX ∈ (0, 1]).
        cost_norm = (cost / COST_MAX) if COST_MAX > 0 else 0.0
        return eig - EIG_COST_LAMBDA * cost_norm

    def select_next_tool(self,
                         remaining_tools: list[str],
                         epsilon: float = RESOLUTION_THRESHOLD
                         ) -> Optional[tuple[str, float]]:
        """
        Select the next tool using the greedy EIG - lambda*cost criterion (lambda=1).

        Returns (tool_id, score) of the best tool, or None if all
        remaining tools have zero EIG (stopping criterion S2).
        """
        scores = {
            t: self.get_eig_score(t, epsilon)
            for t in remaining_tools
            if t not in self.executed_tools
        }

        if not scores or max(scores.values()) <= STOPPING_MIN_GAIN:
            return None

        best = max(scores, key=scores.get)
        return best, scores[best]

    def should_stop(self,
                    remaining_tools: list[str],
                    epsilon: float = RESOLUTION_THRESHOLD,
                    budget_used: float = 0.0,
                    budget_max: float = float("inf")) -> tuple[bool, str]:
        """
        Evaluate stopping criteria:
          S1: all variables resolved (coverage = 100%)
          S2: no remaining tool has EIG/cost > STOPPING_MIN_GAIN
          S3: budget exhausted

        Returns (stop, reason).
        """
        if self.all_resolved(epsilon):
            return True, "S1: all variables resolved"

        if budget_used >= budget_max:
            return True, "S3: budget exhausted"

        best = self.select_next_tool(remaining_tools, epsilon)
        if best is None:
            return True, "S2: no tool has positive marginal EIG"

        return False, ""

    # ── Logging and display ───────────────────────────────────────────────────

    def log_tool_execution(self, tool_id: str,
                           observations: dict[str, str],
                           eig_before: float):
        """Record a tool execution in the history."""
        self.executed_tools.add(tool_id)
        self.history.append({
            "tool":         tool_id,
            "observations": observations,
            "eig_before":   eig_before,
            "resolved_after": self.resolved_count(),
            "coverage_after": self.coverage(),
        })

    def summary(self) -> dict:
        """Return a summary dict for metrics logging."""
        resolved = {}
        for var in OBSERVABLE:
            val = self.get_resolved_value(var)
            resolved[var] = val

        return {
            "resolved_variables": resolved,
            "resolved_count":     self.resolved_count(),
            "coverage":           round(self.coverage(), 4),
            "uncertainties":      {v: round(self.get_uncertainty(v), 4)
                                   for v in OBSERVABLE},
            "tools_executed":     list(self.executed_tools),
            "evidence":           dict(self.evidence),
        }

    def print_beliefs(self):
        """Pretty-print current belief state."""
        print("\n" + "="*70)
        print("BELIEF STATE")
        print("="*70)
        print(f"  {'Variable':<6} {'Resolved':>10}  {'Best value':<20}  {'Uncertainty':>12}")
        print("  " + "-"*55)
        for var in OBSERVABLE:
            dist       = self.beliefs[var]
            best_val   = max(dist, key=dist.get)
            best_prob  = dist[best_val]
            resolved   = "✓" if self.is_resolved(var) else "○"
            uncertainty = self.get_uncertainty(var)
            print(f"  {var:<6} {resolved:>10}  {best_val:<20}  {uncertainty:>12.4f}  ({best_prob:.2f})")
        print(f"\n  Coverage: {self.resolved_count()}/{len(OBSERVABLE)} "
              f"({self.coverage():.1%})")
        print("="*70)
