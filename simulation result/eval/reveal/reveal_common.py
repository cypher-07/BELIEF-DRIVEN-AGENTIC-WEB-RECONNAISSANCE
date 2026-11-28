"""reveal_common.py - value-dependent reveal derived from psi (Study 2, Part A).

Study 1 assumes FULL reveal: a tool reports the true value of every variable it
covers.  The real feature-to-variable mapping psi (Appendix "Feature-to-Variable
Mapping", one row per binary feature f with psi(f) = (C_k, v)) can only report a
value v of C_k when the tool has a feature for that value.  Absence-based
features (waf_none, headers_missing, no_tls, api_none, admin_hidden, ...) count
as features for their value.

This module provides, built on the FROZEN Study 1 / conditions code:

  * PSI                   - the complete psi mapping, transcribed from the
                            appendix, tool id -> list of (variable, value).
  * reveal_sets(net)      - R(a,k) = { v : some feature f of a has psi(f)=(C_k,v) }.
  * unobservable_values   - every (k, v) with v in no R(.,k), with prior mass.
  * query_c / RevealBelief - constraint-aware exact inference: a belief carries
                            hard evidence AND per-variable "allowed value" sets
                            (the support left after informed silence).  With no
                            constraints this reduces bit-for-bit to Study 1.
  * reveal_report / reveal_exclude - the deterministic psi execution model.
  * successors_full / successors_reveal - one-step lookahead kernels for the
                            value function policies (full-reveal assumption vs.
                            the reveal model with a silence outcome per covered
                            variable, so P(o|b,a) includes silence).
  * rollout               - run a selector to termination under V1 or V2 updates.

Nothing in Study 1, conditions_common or partialexec_common is modified.
"""
from __future__ import annotations

import os
import sys

import numpy as np

# ---- locate the frozen code ------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))                 # eval/reveal
ROOT = os.path.dirname(os.path.dirname(HERE))                     # simulation result/
RESULTS = os.path.join(ROOT, "results")
CONDITIONS = os.path.join(RESULTS, "conditions")
for p in (ROOT, RESULTS, CONDITIONS):
    if p not in sys.path:
        sys.path.insert(0, p)

import model as _model                                            # noqa: E402
from model import BayesianNetwork, _Factor                        # noqa: E402
from belief import Belief, RESOLVE_TOL                            # noqa: E402
from actions import build_actions                                 # noqa: E402
import conditions_common as C                                     # noqa: E402  (FROZEN)
import eval_rl_comparison as S1                                   # noqa: E402  (Study 1)

SEED = C.SEED
N = C.N
LAMBDA = C.LAMBDA
MAX_STEPS = 22                       # a tool runs at most once; reveal may need all
TIE_TOL = C.TIE_TOL


# ════════════════════════════════════════════════════════════════════════════
# psi : the complete feature-to-variable mapping (Appendix tables), as
#       tool-id -> list of (variable, value).  One entry per (variable,value)
#       a feature of the tool can assert.  Absence/negative features included.
#       Values use the exact domain strings of model.json.
# ════════════════════════════════════════════════════════════════════════════
PSI: dict[str, list[tuple[str, str]]] = {
    "a1": [("C2", "AWS"), ("C2", "Cloudflare"), ("C2", "GCP"),
           ("C3", "Cloudflare"), ("C3", "Amazon S3")],
    "a2": [("C2", "AWS"), ("C2", "Cloudflare"), ("C2", "GCP"),
           ("C3", "Cloudflare"), ("C3", "Amazon S3"), ("C3", "Google Cloud"),
           ("C4", "CF WAF")],
    "a3": [("C1", "WordPress"), ("C1", "Joomla"), ("C1", "Drupal"),
           ("C11", "Exposed"), ("C12", "Exposed")],
    "a4": [("C3", "Cloudflare"), ("C3", "Amazon S3"),
           ("C8", "TLS 1.3"), ("C8", "TLS 1.2"), ("C8", "None")],
    "a5": [("C9", "SSO/OAuth"), ("C10", "Partial")],
    "a6": [("C1", "WordPress"), ("C3", "Cloudflare"), ("C7", "REST"),
           ("C9", "SSO/OAuth"), ("C11", "Exposed"), ("C12", "Exposed")],
    "a7": [("C1", "WordPress"), ("C1", "Joomla"), ("C1", "Drupal"),
           ("C3", "Cloudflare"),
           ("C5", "React"), ("C5", "Vue"), ("C5", "jQuery"),
           ("C6", "PHP"), ("C6", "Java"), ("C6", "Node.js"), ("C6", "Python")],
    "a8": [("C2", "AWS"), ("C3", "Cloudflare"), ("C3", "Amazon S3")],
    "a9": [("C2", "AWS"), ("C3", "Cloudflare"), ("C3", "Amazon S3")],
    "a10": [("C1", "WordPress"), ("C3", "Cloudflare"), ("C3", "Amazon S3"),
            ("C4", "CF WAF"), ("C4", "AWS WAF"), ("C4", "None"),
            ("C5", "React"), ("C6", "PHP"), ("C6", "Node.js"),
            ("C10", "Full"), ("C10", "Partial"), ("C10", "Missing")],
    "a11": [("C3", "Cloudflare"), ("C4", "CF WAF"), ("C4", "None"),
            ("C8", "TLS 1.3"), ("C8", "TLS 1.2")],
    "a12": [("C1", "WordPress"), ("C11", "Exposed"), ("C11", "Hidden"),
            ("C12", "Exposed"), ("C12", "Hidden")],
    "a13": [("C1", "Drupal"), ("C11", "Exposed"), ("C11", "Hidden")],
    "a14": [("C1", "Joomla"), ("C11", "Exposed"), ("C11", "Hidden"),
            ("C12", "Exposed")],
    "a15": [("C1", "WordPress"), ("C1", "Joomla"), ("C1", "Drupal")],
    "a16": [("C4", "CF WAF"), ("C4", "AWS WAF"), ("C4", "Akamai"), ("C4", "None")],
    "a17": [("C9", "SSO/OAuth"), ("C9", "Local"), ("C9", "None")],
    "a18": [("C1", "WordPress"), ("C4", "CF WAF"),
            ("C10", "Full"), ("C10", "Partial"), ("C10", "Missing"),
            ("C11", "Exposed")],
    "a19": [("C1", "WordPress"), ("C1", "Joomla"), ("C1", "Drupal"),
            ("C11", "Exposed"), ("C12", "Exposed")],
    "a20": [("C8", "TLS 1.3"), ("C8", "TLS 1.2"), ("C8", "None"),
            ("C10", "Full"), ("C10", "Partial")],
    "a21": [("C3", "Cloudflare"), ("C4", "CF WAF"), ("C4", "None"),
            ("C6", "Java"), ("C6", "Node.js"), ("C8", "TLS 1.3")],
    "a22": [("C7", "REST"), ("C7", "None/Other"),
            ("C11", "Exposed"), ("C11", "Hidden"),
            ("C12", "Exposed"), ("C12", "Hidden")],
}


# ════════════════════════════════════════════════════════════════════════════
# Reveal sets R(a,k) and derived quantities
# ════════════════════════════════════════════════════════════════════════════
def reveal_sets(net):
    """R[(tool_id, var)] = frozenset of reportable values.  Validates that the
    set of variables psi touches for a tool equals that tool's model.json
    `covers`, and that every reported value is in the variable's domain."""
    R = {}
    by_tool_vars = {}
    for aid, pairs in PSI.items():
        for (k, v) in pairs:
            assert k in net.domains, f"{aid}: unknown variable {k}"
            assert v in net.domains[k], f"{aid}: {v} not in domain of {k}"
            R.setdefault((aid, k), set()).add(v)
            by_tool_vars.setdefault(aid, set()).add(k)
    R = {key: frozenset(vals) for key, vals in R.items()}
    # cross-check against model.json coverage
    for t in net.spec["tools"]:
        aid = t["id"]
        covers = set(t["covers"])
        assert by_tool_vars.get(aid, set()) == covers, (
            f"{aid}: psi variables {by_tool_vars.get(aid)} != covers {covers}")
    return R


def reveal_set(R, aid, k):
    return R.get((aid, k), frozenset())


def observable_values(net, R):
    """Per variable, the set of values reportable by at least one tool."""
    seen = {v: set() for v in net.observable}
    for (aid, k), vals in R.items():
        seen[k].update(vals)
    return seen


def unobservable_values(net, R):
    """Every (k, v) with v reportable by no tool, with its prior mass P(C_k=v).
    Returns a list of dicts sorted by variable then domain order."""
    b0 = Belief(net)                       # prior belief (no evidence)
    seen = observable_values(net, R)
    labels = {v["id"]: v["label"] for v in net.spec["variables"]}
    out = []
    for k in net.observable:
        for i, v in enumerate(net.domains[k]):
            if v not in seen[k]:
                out.append({"var": k, "label": labels.get(k, k),
                            "value": v, "prior_mass": float(b0.marg[k][i])})
    return out


# ════════════════════════════════════════════════════════════════════════════
# Constraint-aware exact inference (variable elimination with indicator factors)
#   evidence    : dict var -> value         (hard point mass)
#   constraints : dict var -> frozenset     (allowed values; support restriction)
# A variable may be in constraints and not in evidence (informed silence).  A
# variable in evidence ignores any constraint (the hard value dominates).
# With constraints == {} this is identical to net.query / net.marginals.
# ════════════════════════════════════════════════════════════════════════════
def _indicator_factor(net, var, allowed):
    vec = np.zeros(net.dsize[var], dtype=float)
    for v in allowed:
        vec[net.vidx[var][v]] = 1.0
    return _Factor(net, [var], vec)


def query_c(net, query_vars, evidence, constraints=None):
    """Exact P(query_vars | evidence, constraints) by variable elimination.

    Mirrors BayesianNetwork.query but multiplies in a 0/1 indicator factor for
    every constrained (non-evidence) variable - the exact Bayesian update for
    deterministic informed silence (the likelihood is 1 on allowed values, 0
    otherwise).  Returns a normalised array with one axis per query variable."""
    from functools import reduce
    constraints = constraints or {}
    factors = []
    for f in net.factors:
        rf = f.restrict(evidence)
        if rf.vars:
            factors.append(rf)
    for var, allowed in constraints.items():
        if var in evidence:
            continue
        if len(allowed) >= net.dsize[var]:
            continue                       # no information
        fac = _indicator_factor(net, var, allowed)
        factors.append(fac.restrict(evidence))

    qset = set(query_vars)
    hidden = [v for v in net.variables if v not in qset and v not in evidence]
    for v in hidden:
        involved = [f for f in factors if v in f.vars]
        if not involved:
            continue
        rest = [f for f in factors if v not in f.vars]
        prod = reduce(lambda a, b: a.multiply(b), involved)
        factors = rest + [prod.sum_out(v)]

    prod = reduce(lambda a, b: a.multiply(b), factors)
    prod = prod.reorder(list(query_vars))
    t = prod.table.astype(float)
    s = t.sum()
    if s <= 0:                             # inconsistent evidence guard
        t = np.ones_like(t)
        s = t.sum()
    return t / s


_MARG_C_CACHE: dict = {}
_MARG_C_CAP = 500000


def marginals_c(net, evidence, constraints=None):
    """Exact marginals over all 13 variables under evidence + constraints.

    Cached by (evidence, constraints) signature: a belief depends only on the
    SET of evidence/constraints (order-independent), so signatures recur heavily
    across rollouts and the hindsight search."""
    constraints = constraints or {}
    key = (frozenset(evidence.items()),
           frozenset((v, constraints[v]) for v in constraints))
    hit = _MARG_C_CACHE.get(key)
    if hit is not None:
        return hit
    res = {}
    for v in net.variables:
        if v in evidence:
            arr = np.zeros(net.dsize[v])
            arr[net.vidx[v][evidence[v]]] = 1.0
            res[v] = arr
        else:
            res[v] = query_c(net, [v], evidence, constraints)
    if len(_MARG_C_CACHE) >= _MARG_C_CAP:
        _MARG_C_CACHE.clear()
    _MARG_C_CACHE[key] = res
    return res


# ════════════════════════════════════════════════════════════════════════════
# RevealBelief : belief with hard evidence + support constraints.
# ════════════════════════════════════════════════════════════════════════════
class RevealBelief:
    __slots__ = ("net", "evidence", "constraints", "marg", "_cache")

    def __init__(self, net, evidence=None, constraints=None, _cache=None):
        self.net = net
        self.evidence = dict(evidence) if evidence else {}
        # keep only informative constraints (strict subset of the domain, not pinned)
        cons = {}
        if constraints:
            for v, allowed in constraints.items():
                if v in self.evidence:
                    continue
                allowed = frozenset(allowed)
                if len(allowed) < net.dsize[v]:
                    cons[v] = allowed
        self.constraints = cons
        if not cons:
            # identical to Study 1 Belief -> reuse its cached marginals
            self.marg = net.marginals(self.evidence)
        else:
            self.marg = marginals_c(net, self.evidence, cons)

    # ---- queries (same surface as belief.Belief) ---------------------------
    def resolved(self, var, tol=RESOLVE_TOL):
        return float(self.marg[var].max()) >= 1.0 - tol

    def d(self, tol=RESOLVE_TOL):
        return sum(1 for v in self.net.observable if not self.resolved(v, tol))

    def is_terminal(self, tol=RESOLVE_TOL):
        return self.d(tol) == 0

    def encode(self):
        return np.concatenate([self.marg[v] for v in self.net.observable])

    def available(self, actions, tol=RESOLVE_TOL):
        """A(b): tools covering at least one unresolved observable (coverage,
        exactly as Study 1 - coverage does not depend on the reveal model)."""
        return [a for a in actions
                if any(not self.resolved(v, tol) for v in a.covers)]

    # ---- updates -----------------------------------------------------------
    def update_v1(self, reported):
        """V1 'silent = no evidence': add only the reported hard assignments."""
        ev = dict(self.evidence)
        ev.update(reported)
        # a newly pinned var drops any prior constraint on it
        cons = {v: a for v, a in self.constraints.items() if v not in reported}
        return RevealBelief(self.net, ev, cons)

    def update_v2(self, reported, exclude):
        """V2 'informed silence': add reported hard assignments AND intersect
        each silently-covered variable's allowed set with (domain minus the
        tool's reveal set for it)."""
        ev = dict(self.evidence)
        ev.update(reported)
        cons = dict(self.constraints)
        for v, forbidden in exclude.items():
            if v in ev:
                continue
            cur = cons.get(v, frozenset(self.net.domains[v]))
            cons[v] = frozenset(cur) - set(forbidden)
        cons = {v: a for v, a in cons.items() if v not in reported}
        return RevealBelief(self.net, ev, cons)


# ════════════════════════════════════════════════════════════════════════════
# Deterministic psi execution model
# ════════════════════════════════════════════════════════════════════════════
def reveal_report(action, c_star, R):
    """Hard assignments reported by `action` on this target: C_k = v* iff the
    true value v* is in R(a,k)."""
    out = {}
    for k in action.covers:
        if c_star[k] in reveal_set(R, action.id, k):
            out[k] = c_star[k]
    return out


def reveal_exclude(action, c_star, R):
    """For V2: for each covered variable the tool is SILENT on (v* not in
    R(a,k)), the set of values the silence rules out = R(a,k)."""
    out = {}
    for k in action.covers:
        rk = reveal_set(R, action.id, k)
        if c_star[k] not in rk:
            out[k] = rk
    return out


# ════════════════════════════════════════════════════════════════════════════
# One-step lookahead kernels (constraint-aware) for the value-function policies
# ════════════════════════════════════════════════════════════════════════════
_BRANCH_TOL = 1e-12
# The Bernoulli partial-reveal kernel (successors_partial) enumerates
# sum_S prod|dom_S| branches; the CPTs have many near-zero cells, so pruning
# branches below this joint probability and renormalising cuts the branch count
# by an order of magnitude with negligible value error.  Used only by the
# partial kernel (Part B), consistently in training and deployment.
_PARTIAL_PRUNE = 1e-5


def successors_full(net, belief, action):
    """FULL-reveal-assumed successors from a (possibly constrained) belief.

    Every covered-unresolved variable is revealed; branch probabilities
    P(o|b,a) are exact under the belief's evidence AND constraints.  With no
    constraints this reproduces Study 1's actions.successors.  Returns
    (enc, probs, terminal)."""
    cu = [v for v in action.covers if not belief.resolved(v)]
    E, K = belief.evidence, belief.constraints
    if not cu:
        enc = belief.encode()[None, :]
        return enc, np.array([1.0]), np.array([belief.is_terminal()])

    jC = query_c(net, cu, E, K)
    bp = jC.reshape(-1)
    nb = bp.size
    shape = tuple(net.dsize[v] for v in cu)
    coords = np.array(np.unravel_index(np.arange(nb), shape))

    enc = np.zeros((nb, net.enc_dim))
    for w in net.observable:
        off, size = net.enc_slots[w]
        if w in cu:
            p = cu.index(w)
            enc[np.arange(nb), off + coords[p]] = 1.0
        elif belief.resolved(w):
            enc[:, off:off + size] = belief.marg[w][None, :]
        else:
            jW = query_c(net, [w] + cu, E, K).reshape(size, -1)
            with np.errstate(divide="ignore", invalid="ignore"):
                cond = np.where(bp > _BRANCH_TOL, jW / np.where(bp > 0, bp, 1.0), 0.0)
            enc[:, off:off + size] = cond.T

    keep = bp > _BRANCH_TOL
    enc, probs = enc[keep], bp[keep]
    term = np.ones(enc.shape[0], dtype=bool)
    for w in net.observable:
        off, size = net.enc_slots[w]
        term &= enc[:, off:off + size].max(axis=1) >= 1.0 - 1e-9
    return enc, probs, term


def successors_reveal(net, belief, action, R):
    """REVEAL-model successors with a silence outcome per covered variable
    (V1 assumption: silence adds no evidence).  For each covered-unresolved
    variable k the observation is either a reported value v in R(a,k) or
    'silent'; P(o|b,a) aggregates the joint mass, so silence is an explicit
    outcome of the kernel.  Successor beliefs differ only by which variables
    were reported (silence changes nothing), so outcomes that report the same
    set collapse.  Returns (enc, probs, terminal)."""
    cu = [v for v in action.covers if not belief.resolved(v)]
    E, K = belief.evidence, belief.constraints
    if not cu:
        enc = belief.encode()[None, :]
        return enc, np.array([1.0]), np.array([belief.is_terminal()])

    jC = query_c(net, cu, E, K)            # joint over covered-unresolved
    shape = tuple(net.dsize[v] for v in cu)
    # For each variable, map each domain index to an "outcome label":
    #   reported value index (0..|R|-1 within the sorted reveal set) or SILENT.
    rsets = [sorted(reveal_set(R, action.id, v), key=lambda x: net.vidx[v][x])
             for v in cu]
    # outcome label per (var, domain index): the reported value string, or None
    lab = []
    for i, v in enumerate(cu):
        rk = reveal_set(R, action.id, v)
        lab.append([val if val in rk else None for val in net.domains[v]])

    # group joint cells by combined outcome (tuple of reported-value-or-None)
    groups = {}                            # outcome tuple -> prob
    rep_of = {}                            # outcome tuple -> dict reported var->val
    it = np.ndindex(*shape)
    flat = jC.reshape(-1)
    for idx_lin, cell in enumerate(np.ndindex(*shape)):
        p = flat[idx_lin]
        if p <= _BRANCH_TOL:
            continue
        key = tuple(lab[i][cell[i]] for i in range(len(cu)))
        groups[key] = groups.get(key, 0.0) + p
        if key not in rep_of:
            rep_of[key] = {cu[i]: key[i] for i in range(len(cu)) if key[i] is not None}

    encs, probs = [], []
    for key, p in groups.items():
        reported = rep_of[key]
        succ = belief.update_v1(reported) if reported else belief
        encs.append(succ.encode())
        probs.append(p)
    enc = np.stack(encs)
    probs = np.array(probs)
    term = np.ones(enc.shape[0], dtype=bool)
    for w in net.observable:
        off, size = net.enc_slots[w]
        term &= enc[:, off:off + size].max(axis=1) >= 1.0 - 1e-9
    return enc, probs, term


def belief_signature(belief):
    return (frozenset(belief.evidence.items()),
            frozenset((v, belief.constraints[v]) for v in belief.constraints))


_SUCC_CACHE: dict = {}
# Cap kept modest: partial-kernel entries are large (a10 ~ 3500 branches x 44
# floats ~ 1.2 MB each), so a big cap is a memory hazard.  15k bounds the cache
# to ~1-2 GB worst case while keeping a high hit rate on recurring beliefs.
_SUCC_CAP = 15000


def cached_successors(net, belief, action, kind, R=None, p=None):
    """Cache (enc, probs, terminal) by (belief signature, action, kernel).  The
    branch structure depends only on these - not on the value function - so
    caching is exact.  kind in {'full','reveal','partial'}."""
    key = (belief_signature(belief), action.id, kind, p)
    hit = _SUCC_CACHE.get(key)
    if hit is None:
        if len(_SUCC_CACHE) >= _SUCC_CAP:
            _SUCC_CACHE.clear()
        if kind == "full":
            hit = successors_full(net, belief, action)
        elif kind == "reveal":
            hit = successors_reveal(net, belief, action, R)
        elif kind == "partial":
            hit = successors_partial(net, belief, action, p)
        else:
            raise ValueError(kind)
        _SUCC_CACHE[key] = hit
    return hit


def reset_successor_cache():
    _SUCC_CACHE.clear()


def successors_partial(net, belief, action, p):
    """Bernoulli partial-reveal kernel (for the partial-execution retraining,
    Part B): each covered-unresolved variable is revealed independently with
    probability p (and then takes its value), else no evidence.  Branch prob =
    p^|S| (1-p)^(m-|S|) * P(C_S = o | b) over revealed subset S and its values.
    Constraint-aware.  Returns (enc, probs, terminal)."""
    import itertools
    cu = [v for v in action.covers if not belief.resolved(v)]
    E, K = belief.evidence, belief.constraints
    if not cu:
        enc = belief.encode()[None, :]
        return enc, np.array([1.0]), np.array([belief.is_terminal()])
    m = len(cu)
    J = query_c(net, cu, E, K)                 # joint over covered-unresolved
    encs, probs = [], []
    for r in range(m + 1):
        coin = (p ** r) * ((1.0 - p) ** (m - r))
        if coin <= _BRANCH_TOL:
            continue
        for S in itertools.combinations(range(m), r):
            if r == 0:
                encs.append(belief.encode())
                probs.append(coin)
                continue
            axes_sum = tuple(j for j in range(m) if j not in S)
            margS = J.sum(axis=axes_sum) if axes_sum else J
            svars = [cu[j] for j in S]
            for combo in np.ndindex(*[net.dsize[v] for v in svars]):
                pv = float(margS[combo])
                if coin * pv <= _PARTIAL_PRUNE:     # drop negligible branches
                    continue
                rep = {svars[i]: net.domains[svars[i]][combo[i]]
                       for i in range(len(svars))}
                succ = belief.update_v1(rep)
                encs.append(succ.encode())
                probs.append(coin * pv)
    enc = np.stack(encs)
    probs = np.array(probs)
    probs = probs / probs.sum()                 # renormalise after pruning
    term = np.ones(enc.shape[0], dtype=bool)
    for w in net.observable:
        off, size = net.enc_slots[w]
        term &= enc[:, off:off + size].max(axis=1) >= 1.0 - 1e-9
    return enc, probs, term
