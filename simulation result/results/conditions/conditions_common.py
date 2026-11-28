"""conditions_common.py - shared, FROZEN setup for the conditions study.

Phase-1 foundation for the two conditions experiments (model accuracy, cost
weights). It imports the Study 1 code (results/eval_rl_comparison.py) and the
core simulation package, and adds ONLY injection hooks + references + metrics +
plotting style. Default behaviour is identical to Study 1.

Rules honoured here:
  - Study 1 code is imported, never modified.
  - Evaluation targets reuse the Study 1 seeding (seed*1_000_003+ep) from the
    TRUE network.
  - Learned-policy hyperparameters come straight from Study 1 (S1.MB_*, S1.MF_*,
    S1.TRAIN_EPISODES, S1.EVAL_EVERY, ...).
  - The exact-successor cache (S1._SUCC) is keyed by (evidence, action.id) and is
    network-dependent; call reset_successor_cache() whenever the inference
    network changes (every delta in Exp 1).

Once Phase 1 passes, this file is FROZEN. Neither experiment edits it.
"""

from __future__ import annotations

import copy
import os
import sys

import numpy as np

# ---- locate and import Study 1 + the core package --------------------------
HERE = os.path.dirname(os.path.abspath(__file__))          # results/conditions
STUDY1_DIR = os.path.dirname(HERE)                          # results/
ROOT = os.path.dirname(STUDY1_DIR)                          # simulation result/
for p in (ROOT, STUDY1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rl_comparison as S1                              # noqa: E402  (Study 1)
from model import BayesianNetwork                            # noqa: E402
from belief import Belief                                    # noqa: E402
from actions import build_actions, reveal_true               # noqa: E402
from policies import GreedyEIG, RandomPolicy, _norm_uncertainty  # noqa: E402

# Study 1 constants, re-exported so experiments never hard-code them.
SEED = S1.SEED
N = S1.N
TRAIN_EPISODES = S1.TRAIN_EPISODES
EVAL_EVERY = S1.EVAL_EVERY
MAX_STEPS = S1.MAX_STEPS
TIE_TOL = S1.TIE_TOL
LAMBDA = 1.0


# ════════════════════════════ network / cost hooks ═════════════════════════
def true_network():
    """A fresh BayesianNetwork on the unmodified model.json (the TRUE network)."""
    return BayesianNetwork()


def perturb_network(delta, seed=SEED):
    """Return a PERTURBED copy P' of the true network.

    For every CPT row (each parent configuration of each variable, and every
    root prior incl. the latent C_S):
        P'(.|pa) = (1-delta)*P(.|pa) + delta*Q,   Q ~ Dirichlet(1),
    Q drawn once per row from an RNG seeded by (seed, variable, row index), so
    the SAME Q is reused at every delta and only delta changes the strength.
    Rows are renormalised to guard float drift. delta=0 returns an exact copy.
    """
    net = BayesianNetwork()
    for vi, v in enumerate(net.variables):
        arr = net.cpt[v]
        k = net.dsize[v]
        flat = arr.reshape(-1, k)
        for r in range(flat.shape[0]):
            rng = np.random.default_rng(
                (int(seed) * 1_000_003 + vi * 7919 + r) & 0x7FFFFFFF)
            q = rng.dirichlet(np.ones(k))
            row = (1.0 - delta) * flat[r] + delta * q
            s = row.sum()
            flat[r] = row / s if s > 0 else np.ones(k) / k
        net.cpt[v] = flat.reshape(arr.shape)
    # rebuild factors from the perturbed CPTs and drop any cached marginals
    net.factors = [net._node_factor(x) for x in net.variables]
    net._marg_cache = {}
    return net


def build_actions_weighted(net, w1):
    """Actions with cost c(a) = w1*tau_norm + (1-w1)*ell_norm (Exp 2).

    Anchored at the Study 1 stored cost so that w1=0.5 reproduces Study 1
    *bit-exactly*:

        c(a; w1) = stored_cost + (w1 - 0.5) * (tau_norm - ell_norm)

    This is the linear tau/ell blend shifted by the constant residual
    (stored_cost - 0.5*(tau_norm+ell_norm)), which is <=5e-7 because
    model.json's per-tool `cost` was generated from full-precision norms and
    then stored rounded to 6 dp.  Recomputing 0.5*tau+0.5*ell from the stored
    (6-dp) norms differs from `cost` by up to 5e-7 -- enough to tip the brittle
    model-free DQN onto a different cover, so we pin the anchor instead.  At
    w1=0.5 the (w1-0.5) term vanishes and c(a) == stored_cost exactly; the
    endpoints equal tau_norm / ell_norm up to that same <=5e-7 offset.
    """
    acts = build_actions(net)
    by_name = {t["name"]: t for t in net.spec["tools"]}
    for a in acts:
        t = by_name[a.name]
        stored = float(t["cost"])
        a.cost = stored + (w1 - 0.5) * (float(t["tau_norm"]) - float(t["ell_norm"]))
    return acts


def raw_table(net):
    """id -> (tau_s, ell_tokens) in original model.json units (for raw sums)."""
    return {t["id"]: (float(t["tau_s"]), float(t["ell_tokens"]))
            for t in net.spec["tools"]}


def cost_cv(actions):
    """Coefficient of variation std/mean of c(a) across the 22 tools."""
    c = np.array([a.cost for a in actions], dtype=float)
    m = c.mean()
    return float(c.std() / m) if m > 0 else 0.0


def zero_cost_tools(actions):
    return [a.name for a in actions if abs(a.cost) <= 1e-12]


def reset_successor_cache():
    """Clear S1's exact-successor cache. MUST be called when the inference
    network changes, since the cache key ignores which network produced it."""
    S1._SUCC.clear()


# ════════════════════════════ evaluation targets ═══════════════════════════
def eval_targets(net_true, n=N, seed=SEED):
    """The Study 1 held-out targets: seed*1_000_003+ep, from the TRUE network."""
    return [net_true.ancestral_sample(np.random.default_rng(seed * 1_000_003 + ep))
            for ep in range(n)]


# ════════════════════════ hindsight-optimum solvers ════════════════════════
def _tool_masks(net, actions):
    obs = net.observable
    idx = {v: i for i, v in enumerate(obs)}
    masks = []
    for a in actions:
        m = 0
        for v in a.covers:
            if v in idx:
                m |= (1 << idx[v])
        masks.append((m, a.cost))
    return obs, idx, masks


def cover_dp(net, actions):
    """Min-cost DP over 2^12 reveal-masks: dp[m] = cheapest tool set whose
    coverage union == m. Returns (dp, masks_sorted_by_dp, full_mask).
    Target-independent; depends only on coverage + current costs."""
    obs, idx, masks = _tool_masks(net, actions)
    n = len(obs)
    full = (1 << n) - 1
    INF = float("inf")
    dp = [INF] * (1 << n)
    dp[0] = 0.0
    for m in range(1 << n):
        if dp[m] == INF:
            continue
        base = dp[m]
        for cm, c in masks:
            nm = m | cm
            if base + c < dp[nm]:
                dp[nm] = base + c
    order = sorted((m for m in range(1 << n) if dp[m] < INF), key=lambda m: dp[m])
    return dp, order, full


def opt_cover(net, actions):
    """Pure set cover: cheapest tools whose coverage includes all 12 vars."""
    dp, _, full = cover_dp(net, actions)
    return dp[full]


def opt_model(net, actions, c_star, dp_order=None):
    """Cheapest tool set that drives the P'-belief to terminal given the true
    values of this target (same resolution rule as the agents). Inference can
    resolve extra vars, so opt_model <= opt_cover. Returns the min cost."""
    obs = net.observable
    if dp_order is None:
        dp, order, _ = cover_dp(net, actions)
    else:
        dp, order, _ = dp_order
    for m in order:                       # masks in increasing cost
        ev = {obs[i]: c_star[obs[i]] for i in range(len(obs)) if (m >> i) & 1}
        if Belief(net, ev).is_terminal():
            return dp[m]
    return dp[(1 << len(obs)) - 1]        # full cover always terminal


# ════════════════════════════ per-target rollouts ══════════════════════════
def _accuracy(net, belief, c_star):
    """MAP-vs-true accuracy at termination, split covered vs inferred.

    covered  = observable vars with hard evidence (revealed by an executed tool)
    inferred = the remaining observable vars (resolved, if at all, by inference)
    Returns (acc_all, acc_covered, acc_inferred, n_covered, n_inferred).
    """
    obs = net.observable
    covered = [v for v in obs if v in belief.evidence]
    inferred = [v for v in obs if v not in belief.evidence]
    def ok(v):
        mp = net.domains[v][int(np.argmax(belief.marg[v]))]
        return 1.0 if mp == c_star[v] else 0.0
    all_ok = [ok(v) for v in obs]
    cov_ok = [ok(v) for v in covered]
    inf_ok = [ok(v) for v in inferred]
    return (float(np.mean(all_ok)),
            float(np.mean(cov_ok)) if cov_ok else float("nan"),
            float(np.mean(inf_ok)) if inf_ok else float("nan"),
            len(covered), len(inferred))


def _finish(net, actions, belief, executed, cost, c_star, raw):
    acc_all, acc_cov, acc_inf, n_cov, n_inf = _accuracy(net, belief, c_star)
    ex = [a for a in actions if a.id in executed]
    names = [a.name for a in ex]
    rt = sum(raw[a.id][0] for a in ex)
    rtok = sum(raw[a.id][1] for a in ex)
    return {
        "cost": cost, "n_tools": len(executed), "tools_run": "|".join(names),
        "resolved": bool(belief.is_terminal()),
        "res_acc_all": acc_all, "res_acc_covered": acc_cov,
        "res_acc_inferred": acc_inf, "n_covered": n_cov, "n_inferred": n_inf,
        "raw_time": rt, "raw_tokens": rtok,
    }


def greedy_record(net, actions, c_star, raw, lam=LAMBDA,
                  eps_resolve=1e-9, delta_stop=1e-6):
    """Greedy EIG rollout (replicates S1.GreedyEIG.run) returning a full record."""
    b, cost, executed = Belief(net), 0.0, set()
    while True:
        if all(float(b.marg[v].max()) >= 1.0 - eps_resolve for v in net.observable):
            break
        unexec = [a for a in actions if a.id not in executed]
        if not unexec:
            break
        U = _norm_uncertainty(net, b)
        best_score, best_a = max(
            ((sum(U[v] for v in a.covers) - lam * a.cost, a) for a in unexec),
            key=lambda t: t[0])
        if best_score < delta_stop:
            break
        b = b.update(reveal_true(best_a, b, c_star))
        executed.add(best_a.id)
        cost += best_a.cost
    return _finish(net, actions, b, executed, cost, c_star, raw)


def mb_record(net, actions, c_star, vmodel, raw):
    b, executed, cost, steps = Belief(net), set(), 0.0, 0
    while not b.is_terminal() and steps < MAX_STEPS:
        a = S1.mb_select(net, actions, b, executed, vmodel)
        if a is None:
            break
        b = b.update(reveal_true(a, b, c_star)); executed.add(a.id)
        cost += a.cost; steps += 1
    return _finish(net, actions, b, executed, cost, c_star, raw)


def mf_record(net, actions, c_star, qmodel, raw):
    b, executed, cost, steps = Belief(net), set(), 0.0, 0
    while not b.is_terminal() and steps < MAX_STEPS:
        mask = S1.avail_mask(b, actions, executed)
        idx = S1.greedy_q_action(qmodel.predict(b.encode())[0], mask)
        if idx is None:
            break
        a = actions[idx]
        b = b.update(reveal_true(a, b, c_star)); executed.add(a.id)
        cost += a.cost; steps += 1
    return _finish(net, actions, b, executed, cost, c_star, raw)


def random_record(net, actions, c_star, raw, rng):
    b, executed, cost, steps = Belief(net), set(), 0.0, 0
    while not b.is_terminal() and steps < MAX_STEPS:
        avail = [a for a in b.available(actions) if a.id not in executed]
        if not avail:
            break
        a = avail[rng.integers(len(avail))]
        b = b.update(reveal_true(a, b, c_star)); executed.add(a.id)
        cost += a.cost; steps += 1
    return _finish(net, actions, b, executed, cost, c_star, raw)


# ════════════════════ training with split sampling (Exp 1) ═════════════════
# Replicates S1.train_modelbased / S1.train_modelfree EXACTLY (same RNG order),
# but draws training C* from `net_sample` while all inference uses `net_infer`.
# When net_sample is net_infer these are bit-identical to Study 1.
def train_mb(net_infer, net_sample, actions, episodes, seed,
             targets=None, verbose=False):
    S1n = S1
    v = S1n.MLP(net_infer.enc_dim, hidden=S1n.MB_HIDDEN, lr=S1n.MB_LR, seed=seed)
    vt = S1n.MLP(net_infer.enc_dim, hidden=S1n.MB_HIDDEN, lr=S1n.MB_LR, seed=seed)
    vt.copy_params_from(v)
    roll = np.random.default_rng(seed + 1)
    batch = np.random.default_rng(seed + 2)
    buffer, losses, curve = [], [], []

    def target_value(b):
        avail = b.available(actions)
        return 0.0 if not avail else min(
            S1n.lookahead(net_infer, b, a, vt) for a in avail)

    for i in range(1, episodes + 1):
        c_star = net_sample.ancestral_sample(roll)
        b, executed, steps = Belief(net_infer), set(), 0
        while not b.is_terminal() and steps < S1n.MAX_STEPS:
            buffer.append(b)
            if len(buffer) > S1n.MB_BUFCAP:
                buffer.pop(0)
            a = S1n.mb_select(net_infer, actions, b, executed, v)
            if a is None:
                break
            b = b.update(reveal_true(a, b, c_star)); executed.add(a.id); steps += 1
        if buffer:
            kk = min(S1n.MB_BATCH, len(buffer))
            idx = batch.choice(len(buffer), size=kk, replace=False)
            sample = [buffer[j] for j in idx]
            X = np.stack([bb.encode() for bb in sample])
            y = np.array([target_value(bb) for bb in sample])
            loss = v.train_step(X, y)
        else:
            loss = 0.0
        losses.append(loss)
        if i % S1n.MB_SYNC == 0:
            vt.copy_params_from(v)
        if targets is not None and i % S1n.EVAL_EVERY == 0:
            rr = [mb_record(net_infer, actions, cs, v, raw_table(net_infer))
                  for cs in targets]
            curve.append((i, float(np.mean([r["cost"] for r in rr])),
                          float(np.mean([1.0 if r["resolved"] else 0.0 for r in rr]))))
    return v, losses, curve


def train_mf(net_infer, net_sample, actions, episodes, seed,
             targets=None, verbose=False):
    S1n = S1
    n_act = len(actions)
    q = S1n.QMLP(net_infer.enc_dim, n_act, seed=seed)
    qt = S1n.QMLP(net_infer.enc_dim, n_act, seed=seed)
    qt.copy_from(q)
    roll = np.random.default_rng(seed + 1)
    batch = np.random.default_rng(seed + 2)
    eps_rng = np.random.default_rng(seed + 3)
    cap, d = S1n.MF_BUFCAP, net_infer.enc_dim
    phi = np.zeros((cap, d)); phi2 = np.zeros((cap, d))
    act = np.zeros(cap, dtype=int); rew = np.zeros(cap)
    done = np.zeros(cap, dtype=bool); nmask = np.zeros((cap, n_act), dtype=bool)
    size = head = grad = 0
    losses, curve = [], []
    anneal = int(episodes * S1n.MF_EPS_FRAC)

    def epsilon(ep):
        if ep >= anneal:
            return S1n.MF_EPS_END
        return S1n.MF_EPS_START + (S1n.MF_EPS_END - S1n.MF_EPS_START) * (ep / anneal)

    for ep in range(1, episodes + 1):
        eps = epsilon(ep)
        c_star = net_sample.ancestral_sample(roll)
        b, executed, steps, ep_losses = Belief(net_infer), set(), 0, []
        while not b.is_terminal() and steps < S1n.MAX_STEPS:
            mask = S1n.avail_mask(b, actions, executed)
            if not mask.any():
                break
            phi_b = b.encode()
            if eps_rng.random() < eps:
                valid = np.flatnonzero(mask)
                idx = int(valid[eps_rng.integers(len(valid))])
            else:
                idx = S1n.greedy_q_action(q.predict(phi_b)[0], mask)
            a = actions[idx]
            b2 = b.update(reveal_true(a, b, c_star))
            executed2 = executed | {a.id}
            nmsk = S1n.avail_mask(b2, actions, executed2)
            term = b2.is_terminal() or (not nmsk.any())
            phi[head] = phi_b; phi2[head] = b2.encode(); act[head] = idx
            rew[head] = -a.cost; done[head] = term; nmask[head] = nmsk
            head = (head + 1) % cap; size = min(size + 1, cap)
            b, executed, steps = b2, executed2, steps + 1
            if size >= S1n.MF_WARMUP:
                bi = batch.integers(0, size, size=S1n.MF_BATCH)
                qn = qt.predict(phi2[bi])
                qn = np.where(nmask[bi], qn, -np.inf)
                mx = np.where(nmask[bi].any(axis=1), qn.max(axis=1), 0.0)
                tgt = rew[bi] + S1n.MF_GAMMA * np.where(done[bi], 0.0, mx)
                ep_losses.append(q.train_step(phi[bi], act[bi], tgt))
                grad += 1
                if grad % S1n.MF_TARGET_SYNC == 0:
                    qt.copy_from(q)
        losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        if targets is not None and ep % S1n.EVAL_EVERY == 0:
            rr = [mf_record(net_infer, actions, cs, q, raw_table(net_infer))
                  for cs in targets]
            curve.append((ep, float(np.mean([r["cost"] for r in rr])),
                          float(np.mean([1.0 if r["resolved"] else 0.0 for r in rr]))))
    return q, losses, curve


# ════════════════════════════════ metrics ══════════════════════════════════
def ci95(x):
    x = np.asarray(x, dtype=float)
    m, sd, n = x.mean(), x.std(ddof=1), len(x)
    h = 1.96 * sd / np.sqrt(n)
    return float(m), float(m - h), float(m + h)


def gap(mean_cost, mean_opt):
    return float((mean_cost - mean_opt) / mean_opt) if mean_opt > 0 else float("nan")


def paired(a_costs, b_costs, tie_tol=TIE_TOL):
    """Paired a-b: mean diff (+95% CI), win/tie/loss fractions (win = a cheaper)."""
    d = np.asarray(a_costs, float) - np.asarray(b_costs, float)
    m, lo, hi = ci95(d)
    win = float(np.mean(d < -tie_tol))
    tie = float(np.mean(np.abs(d) <= tie_tol))
    loss = float(np.mean(d > tie_tol))
    return {"mean_diff": m, "ci95_low": lo, "ci95_high": hi,
            "win_frac": win, "tie_frac": tie, "loss_frac": loss}


# ════════════════════════════ plotting style ═══════════════════════════════
# Colour-blind-safe (Okabe-Ito) with distinct markers so figures read in grey.
POLICY_LABEL = {
    "greedy": "Greedy EIG", "greedy_tuned": "Greedy EIG (tuned)",
    "modelbased": "Model-based", "modelfree": "Model-free", "random": "Random",
    "opt": "Hindsight optimum",
}
POLICY_COLOR = {
    "greedy": "#D55E00", "greedy_tuned": "#E69F00", "modelbased": "#009E73",
    "modelfree": "#0072B2", "random": "#999999", "opt": "#000000",
}
POLICY_MARKER = {
    "greedy": "s", "greedy_tuned": "D", "modelbased": "o", "modelfree": "^",
    "random": "v", "opt": "x",
}


def style_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt
