"""belief.py - belief state over the configuration variables.

A belief is represented canonically by the set of hard-evidence assignments on
observable variables gathered so far; the marginals over all 13 variables are
computed by exact inference (model.BayesianNetwork.marginals).

Implements, from Chapter 3 (formal_model.tex) and Chapter 4
(theoretical_analysis.tex):
  - Definition "Belief State"      -> Belief (marginals are the sufficient
                                      statistic under hard evidence; CS is
                                      maintained internally, not part of B_t)
  - Definition "Belief Update" + "Belief Propagation" -> Belief.update
  - d(b), number of unresolved variables, exact case epsilon = 0 -> Belief.d
  - Definition "Belief Encoding" (phi(b) in R^44) -> Belief.encode
  - A(b), tools covering an unresolved variable  -> Belief.available
"""

from __future__ import annotations

import numpy as np

RESOLVE_TOL = 1e-9  # exact-case point mass: max_v P(C_k=v) >= 1 - RESOLVE_TOL


class Belief:
    def __init__(self, net, evidence=None):
        self.net = net
        # Only observable hard assignments are stored (actions never cover CS).
        self.evidence = dict(evidence) if evidence else {}
        self.marg = net.marginals(self.evidence)  # exact propagation over all 13

    # ---------------------------------------------------------------- queries ---
    def resolved(self, var, tol: float = RESOLVE_TOL) -> bool:
        """A variable is resolved when its marginal is a point mass (eps=0)."""
        return float(self.marg[var].max()) >= 1.0 - tol

    def d(self, tol: float = RESOLVE_TOL) -> int:
        """Number of UNRESOLVED observable variables (Chapter 4 d(b))."""
        return sum(1 for v in self.net.observable if not self.resolved(v, tol))

    def is_terminal(self, tol: float = RESOLVE_TOL) -> bool:
        return self.d(tol) == 0

    def encode(self) -> np.ndarray:
        """44-dim concatenation of the 12 observable marginals (Belief Encoding)."""
        return np.concatenate([self.marg[v] for v in self.net.observable])

    def available(self, actions, tol: float = RESOLVE_TOL):
        """A(b): actions covering at least one unresolved observable variable."""
        return [a for a in actions
                if any(not self.resolved(v, tol) for v in a.covers)]

    # ----------------------------------------------------------------- update ---
    def update(self, assignments) -> "Belief":
        """Hard update on `assignments` followed by exact propagation."""
        ev = dict(self.evidence)
        ev.update(assignments)
        return Belief(self.net, ev)
