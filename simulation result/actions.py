"""actions.py - the 22-action pool and the planning-model transition.

Each action is defined only by a scalar cost and a coverage list, both taken
verbatim from model.json (costs are the already-normalised values in the file;
nothing is re-estimated).

Implements, from Chapter 3 / Chapter 4:
  - the tool pool A and cov(a)                      -> build_actions / Action
  - Assumption "Planning model" (an action reveals the true value of every
    variable it covers)                             -> reveal_true
  - closed-form one-step lookahead branch successors with branch probabilities
    P(b'|b,a) computed exactly from the network (never sampled) -> successors
"""

from __future__ import annotations

import numpy as np

_BRANCH_TOL = 1e-12  # prune zero-probability branches


class Action:
    __slots__ = ("id", "name", "cost", "covers")

    def __init__(self, id_, name, cost, covers):
        self.id = id_
        self.name = name
        self.cost = float(cost)
        self.covers = list(covers)

    def __repr__(self):
        return f"Action({self.id}:{self.name}, c={self.cost:.4f})"


def build_actions(net):
    """Build the 22 actions from model.json (cost and covers)."""
    return [Action(t["id"], t["name"], t["cost"], t["covers"])
            for t in net.spec["tools"]]


def reveal_true(action, belief, c_star, reveal_subset=False, rng=None):
    """Planning model: running `action` reveals the true value (from c_star) of
    every variable it covers.  Returns the dict of revealed assignments.

    reveal_subset (default off) models execution mismatch where a tool reports
    only some covered variables; included for completeness per Chapter 3.
    """
    covers = action.covers
    if reveal_subset and rng is not None and len(covers) > 1:
        k = rng.integers(1, len(covers) + 1)
        covers = list(rng.choice(covers, size=k, replace=False))
    return {v: c_star[v] for v in covers}


def successors(net, belief, action):
    """Exact one-step lookahead successor encodings and branch probabilities.

    Returns (enc, probs, terminal) where, for each reachable successor belief
    b' = tau(b, a, o):
      - enc[j]       is phi(b')  (the 44-dim encoding),
      - probs[j]     is P(b'|b,a) = joint P(covered-unresolved = o | b),
      - terminal[j]  is True iff every observable is resolved in b'.
    The expectation sum_j probs[j]*V(enc[j]) is therefore exact, not sampled.
    """
    cu = [v for v in action.covers if not belief.resolved(v)]
    E = belief.evidence

    if not cu:
        # Redundant action (all covered vars already resolved): single successor
        # equal to the current belief.  (Not reached for actions in A(b).)
        enc = belief.encode()[None, :]
        return enc, np.array([1.0]), np.array([belief.is_terminal()])

    jC = net.query(cu, E)                       # P(covered-unresolved | b)
    bp = jC.reshape(-1)                          # branch probabilities, C-order
    nb = bp.size
    shape = tuple(net.dsize[v] for v in cu)
    coords = np.array(np.unravel_index(np.arange(nb), shape))  # (len(cu), nb)

    enc = np.zeros((nb, net.enc_dim))
    for w in net.observable:
        off, size = net.enc_slots[w]
        if w in cu:
            # w is revealed in every branch -> one-hot at its branch value.
            p = cu.index(w)
            enc[np.arange(nb), off + coords[p]] = 1.0
        elif belief.resolved(w):
            # unchanged point mass across all branches.
            enc[:, off:off + size] = belief.marg[w][None, :]
        else:
            # P(w | b, covered = o) for every branch, in one exact query.
            jW = net.query([w] + cu, E).reshape(size, -1)  # (|w|, nb)
            with np.errstate(divide="ignore", invalid="ignore"):
                cond = np.where(bp > _BRANCH_TOL, jW / np.where(bp > 0, bp, 1.0), 0.0)
            enc[:, off:off + size] = cond.T

    keep = bp > _BRANCH_TOL
    enc, probs = enc[keep], bp[keep]

    # Terminal iff every observable block is a point mass.
    term = np.ones(enc.shape[0], dtype=bool)
    for w in net.observable:
        off, size = net.enc_slots[w]
        term &= enc[:, off:off + size].max(axis=1) >= 1.0 - 1e-9
    return enc, probs, term
