"""reveal_policies.py - selectors, rollouts, references for the reveal study.

Policies are DEPLOYED UNCHANGED (as in Study 1 / the partial-execution study):
the selector mirrors Study 1's selection + stopping rules exactly, and only the
EXECUTION (what a tool reports) follows the value-dependent reveal model.  A
policy uses the one-step-lookahead kernel it was built/trained with:
  * Greedy / Greedy-full : EIG from normalised uncertainty (no kernel).
  * MB-full              : full-reveal kernel (successors_full).
  * MB-reveal (retrained): reveal kernel with silence outcomes (successors_reveal).
  * MF                   : masked greedy over Q (no kernel).

Belief updates follow V1 ('silent = no evidence') or V2 ('informed silence').
References: per-target hindsight optimum (max resolved, then min cost) by exact
uniform-cost search over belief signatures, and the reveal-independent min-cost
set cover via scipy.optimize.milp evaluated under the reveal model.
"""
from __future__ import annotations

import heapq

import numpy as np

import reveal_common as RC
from reveal_common import (RevealBelief, reveal_report, reveal_exclude,
                           successors_full, successors_reveal)
import eval_rl_comparison as S1
import conditions_common as C

LAMBDA = RC.LAMBDA
MAX_STEPS = RC.MAX_STEPS            # 22: each tool runs at most once


# ════════════════════════════ selectors ════════════════════════════════════
def greedy_select(delta_stop, available_only=False):
    """Greedy EIG selector.

    Canonical Greedy (default): delta_stop = 1e-6, candidates = ALL unexecuted
    actions (redundant tools remain candidates, Prop. 'Redundant tools'); stops
    on S1 (all resolved), S4 (all executed) or S2 (best net score < delta).
    This reproduces Study 1 bit-for-bit.

    Greedy-full: delta_stop = -inf and available_only = True -> no S2, and the
    candidate/stopping set matches the learned policies exactly: choose among
    A(b)\\executed (unexecuted tools covering an UNRESOLVED variable) and stop
    when all variables are resolved (S1) or A(b) is empty."""
    def sel(net, actions, b, executed, eps_resolve=1e-9):
        if all(float(b.marg[v].max()) >= 1.0 - eps_resolve for v in net.observable):
            return None                                  # S1
        if available_only:
            cand = [a for a in b.available(actions) if a.id not in executed]
        else:
            cand = [a for a in actions if a.id not in executed]
        if not cand:                                     # S4 / A(b) empty
            return None
        U = C._norm_uncertainty(net, b)
        best_score, best_a = max(
            ((sum(U[v] for v in a.covers) - LAMBDA * a.cost, a) for a in cand),
            key=lambda t: t[0])
        return best_a if best_score >= delta_stop else None   # S2
    return sel


def _lookahead(net, b, a, vmodel, succ_fn):
    enc, probs, term = succ_fn(net, b, a)
    vals = vmodel.predict(enc)
    vals = np.where(term, 0.0, vals)
    return a.cost + float(np.sum(probs * vals))


def mb_select(vmodel, reveal_R=None):
    """Model-based selector.  reveal_R None -> full-reveal lookahead;
    reveal_R given -> reveal-kernel lookahead (silence outcomes)."""
    if reveal_R is None:
        succ = lambda net, b, a: RC.cached_successors(net, b, a, "full")
    else:
        succ = lambda net, b, a: RC.cached_successors(net, b, a, "reveal", R=reveal_R)

    def sel(net, actions, b, executed):
        avail = [a for a in b.available(actions) if a.id not in executed]
        if not avail:
            return None
        return min(avail, key=lambda a: _lookahead(net, b, a, vmodel, succ))
    return sel


def mb_select_partial(vmodel, p):
    """Model-based selector whose lookahead uses the Bernoulli partial-reveal
    kernel at probability p (for the partial-retrained MB, deployed unchanged)."""
    succ = lambda net, b, a: RC.cached_successors(net, b, a, "partial", p=p)

    def sel(net, actions, b, executed):
        avail = [a for a in b.available(actions) if a.id not in executed]
        if not avail:
            return None
        return min(avail, key=lambda a: _lookahead(net, b, a, vmodel, succ))
    return sel


def mf_select(qmodel):
    def sel(net, actions, b, executed):
        mask = S1.avail_mask(b, actions, executed)
        idx = S1.greedy_q_action(qmodel.predict(b.encode())[0], mask)
        return actions[idx] if idx is not None else None
    return sel


def random_select(rng):
    def sel(net, actions, b, executed):
        avail = [a for a in b.available(actions) if a.id not in executed]
        return avail[rng.integers(len(avail))] if avail else None
    return sel


# ════════════════════════════ rollout ══════════════════════════════════════
def rollout(net, actions, c_star, R, select, variant, raw=None):
    """One episode under the deterministic psi reveal model.  variant in
    {'v1','v2'}.  Stop when all observables resolved (point mass) or the
    selector returns None; never run a tool twice; cap at MAX_STEPS."""
    b = RevealBelief(net)
    executed, cost, steps = set(), 0.0, 0
    while not b.is_terminal() and steps < MAX_STEPS:
        a = select(net, actions, b, executed)
        if a is None:
            break
        rep = reveal_report(a, c_star, R)
        if variant == "v1":
            b = b.update_v1(rep)
        else:
            b = b.update_v2(rep, reveal_exclude(a, c_star, R))
        executed.add(a.id)
        cost += a.cost
        steps += 1
    return _record(net, actions, b, executed, cost, c_star, raw)


def _record(net, actions, b, executed, cost, c_star, raw):
    obs = net.observable
    resolved_flags = {v: bool(b.resolved(v)) for v in obs}
    n_resolved = sum(resolved_flags.values())
    def mapv(v):
        return net.domains[v][int(np.argmax(b.marg[v]))]
    acc_all = float(np.mean([1.0 if mapv(v) == c_star[v] else 0.0 for v in obs]))
    acc_per = {v: (1.0 if mapv(v) == c_star[v] else 0.0) for v in obs}
    ex = [a for a in actions if a.id in executed]
    rec = {
        "cost": cost, "n_tools": len(executed),
        "tools_run": "|".join(a.name for a in ex),
        "resolved_all": bool(b.is_terminal()),
        "n_resolved": n_resolved,
        "acc_all": acc_all,
        "resolved_flags": resolved_flags,
        "acc_per": acc_per,
    }
    if raw is not None:
        rec["raw_time"] = sum(raw[a.id][0] for a in ex)
        rec["raw_tokens"] = sum(raw[a.id][1] for a in ex)
    return rec


# ════════════════════════════ references ═══════════════════════════════════
def _apply_tool(belief, a, c_star, R, variant):
    rep = reveal_report(a, c_star, R)
    if variant == "v1":
        return belief.update_v1(rep)
    return belief.update_v2(rep, reveal_exclude(a, c_star, R))


def _resolved_count(belief, obs):
    return sum(1 for v in obs if belief.resolved(v))


def _sig(belief):
    ev = frozenset(belief.evidence.items())
    cons = frozenset((v, belief.constraints[v]) for v in belief.constraints)
    return (ev, cons)


def max_resolved(net, actions, c_star, R, variant):
    """Resolved count under the maximal tool set (all tools).  Monotonicity of
    resolution in evidence makes this the attainable maximum -> the target is
    'fully resolvable' iff this equals 12.  Returns (r_max, cost_all, belief)."""
    b = RevealBelief(net)
    cost = 0.0
    for a in actions:
        b = _apply_tool(b, a, c_star, R, variant)
        cost += a.cost
    return _resolved_count(b, net.observable), cost, b


def hindsight(net, actions, c_star, R, variant, r_max=None, cap=300000):
    """Per-target hindsight optimum under the reveal model: the min-cost tool
    set that maximises the number of resolved variables (= r_max, attained by
    all tools), then minimises cost.  Exact uniform-cost (Dijkstra) search over
    belief signatures; deterministic per-target transitions make many tool
    orders collapse to one signature.  Returns dict(cost, n_tools, n_resolved,
    capped)."""
    obs = net.observable
    if r_max is None:
        r_max, _, _ = max_resolved(net, actions, c_star, R, variant)
    start = RevealBelief(net)
    if _resolved_count(start, obs) == r_max:
        return {"cost": 0.0, "n_tools": 0, "n_resolved": r_max, "capped": False}
    # heap entries: (cost, counter, n_tools, executed_frozenset, belief)
    best = {_sig(start): 0.0}
    final = set()                       # signatures already popped (finalised)
    cnt = 0
    heap = [(0.0, cnt, 0, frozenset(), start)]
    pops = 0
    while heap:
        cost, _, nt, executed, b = heapq.heappop(heap)
        bsig = _sig(b)
        if bsig in final:
            continue
        final.add(bsig)
        pops += 1
        if _resolved_count(b, obs) == r_max:
            return {"cost": cost, "n_tools": nt, "n_resolved": r_max, "capped": False}
        if pops > cap:
            break
        for a in actions:
            if a.id in executed:
                continue
            nb = _apply_tool(b, a, c_star, R, variant)
            nsig = _sig(nb)
            if nsig == bsig or nsig in final:   # tool adds nothing / already done
                continue
            ncost = cost + a.cost
            if ncost < best.get(nsig, float("inf")) - 1e-15:
                best[nsig] = ncost
                cnt += 1
                heapq.heappush(heap, (ncost, cnt, nt + 1, executed | {a.id}, nb))
    # fell through / capped: full tool set is a valid (upper-bound) achiever
    _, cost_all, _ = max_resolved(net, actions, c_star, R, variant)
    return {"cost": cost_all, "n_tools": len(actions), "n_resolved": r_max,
            "capped": True}


def milp_set_cover(net, actions):
    """Reveal-independent min-cost set cover via scipy.optimize.milp: pick tools
    minimising total cost s.t. every observable is covered by >=1 chosen tool.
    Returns (tool_ids, cost)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    obs = net.observable
    n = len(actions)
    c = np.array([a.cost for a in actions], dtype=float)
    A = np.zeros((len(obs), n))
    for j, a in enumerate(actions):
        for v in a.covers:
            A[obs.index(v), j] = 1.0
    con = LinearConstraint(A, lb=np.ones(len(obs)), ub=np.full(len(obs), np.inf))
    res = milp(c=c, constraints=[con], integrality=np.ones(n),
               bounds=Bounds(0, 1))
    x = np.round(res.x).astype(int)
    chosen = [actions[j].id for j in range(n) if x[j] == 1]
    return chosen, float(res.fun)
