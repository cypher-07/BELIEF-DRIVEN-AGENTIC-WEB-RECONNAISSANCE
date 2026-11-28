"""eval_rl_comparison.py - four-policy evaluation on the 12-variable web model.

Fresh, consolidated run comparing, on the SAME 1000 paired targets C* (seed 0),
under the planning model (full reveal, delta = 0, exact inference):

  Greedy      - Greedy EIG, lambda = 1, stopping rules S1-S4           (no training)
  ModelBased  - fitted value iteration, exact one-step lookahead        (Policy 2)
  ModelFree   - model-free DQN over tools, action-masked                (Policy 3)
  Random      - uniform over available, unexecuted tools                (reference)

Cost normalisation = MIN-MAX (tau, ell each scaled to [0,1] across the 22-tool
pool; c = 0.5*tau_norm + 0.5*ell_norm), taken verbatim from model.json.

Both learned policies get a fair budget (up to 20000 training episodes); every
500 episodes each is evaluated greedily on the same fixed 1000 targets, giving a
learning curve. Per-episode training loss is saved for both (FVI regression loss
for ModelBased, TD loss for ModelFree).

Deterministic given --seed. Exact variable-elimination inference in Greedy and
ModelBased (no sampled expectations); action masking in ModelFree for both
selection and the TD target. No network access, no external tools.

    python eval_rl_comparison.py --seed 0
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)

from model import BayesianNetwork                         # noqa: E402
from belief import Belief                                 # noqa: E402
from actions import build_actions, reveal_true, successors  # noqa: E402
from policies import GreedyEIG, RandomPolicy, MLP         # noqa: E402

# This script lives in the results/ folder itself; outputs go beside it
# (the core sim package is imported from the parent directory).
OUT = HERE
FIGS = os.path.join(OUT, "figures")

# ---- configuration ---------------------------------------------------------
SEED = 0
N = 1000                     # paired evaluation targets
TRAIN_EPISODES = 20000       # fair budget for both learned policies
EVAL_EVERY = 500             # learning-curve checkpoint cadence
MATCHED = 2000               # the matched-budget reference checkpoint
MAX_STEPS = 12
TIE_TOL = 1e-9

# ModelBased (FVI) hyper-parameters  (MLP 44->64->1)
MB_HIDDEN, MB_LR, MB_SYNC, MB_BATCH, MB_BUFCAP = 64, 1e-3, 20, 128, 20000
# ModelFree (DQN) hyper-parameters   (MLP 44->128->22)
MF_HIDDEN, MF_LR, MF_GAMMA, MF_BATCH, MF_BUFCAP = 128, 1e-3, 1.0, 128, 50000
MF_WARMUP, MF_TARGET_SYNC = 1000, 500
MF_EPS_START, MF_EPS_END, MF_EPS_FRAC = 1.0, 0.05, 0.75

# ---- exact successor cache (shared by FVI training + ModelBased eval) ------
# successors(net, belief, action) depends ONLY on (evidence set, action): the
# branch encodings and probabilities P(b'|b,a) are a function of the network and
# the covered-unresolved variables, not of the value function. Caching them is
# therefore exact, not an approximation. Bounded with a hard clear to cap memory.
_SUCC: dict = {}
_SUCC_CAP = 400000


def cached_successors(net, belief, action):
    key = (frozenset(belief.evidence.items()), action.id)
    hit = _SUCC.get(key)
    if hit is None:
        if len(_SUCC) >= _SUCC_CAP:
            _SUCC.clear()
        hit = successors(net, belief, action)
        _SUCC[key] = hit
    return hit


def lookahead(net, belief, action, vmodel):
    """c(a) + sum_{b'} P(b'|b,a) V_hat(b'), V_hat(terminal)=0 (exact sum)."""
    enc, probs, term = cached_successors(net, belief, action)
    vals = vmodel.predict(enc)
    vals = np.where(term, 0.0, vals)
    return action.cost + float(np.sum(probs * vals))


# ───────────────────────────── ModelBased (FVI) ─────────────────────────────
def mb_select(net, actions, belief, executed, vmodel):
    avail = [a for a in belief.available(actions) if a.id not in executed]
    if not avail:
        return None
    return min(avail, key=lambda a: lookahead(net, belief, a, vmodel))


def mb_rollout(net, actions, c_star, vmodel):
    b, executed, cost, steps = Belief(net), set(), 0.0, 0
    while not b.is_terminal() and steps < MAX_STEPS:
        a = mb_select(net, actions, b, executed, vmodel)
        if a is None:
            break
        b = b.update(reveal_true(a, b, c_star))
        executed.add(a.id)
        cost += a.cost
        steps += 1
    nres = sum(1 for v in net.observable if b.resolved(v))
    return cost, steps, nres, b.is_terminal()


def train_modelbased(net, actions, targets, episodes, seed, verbose=True):
    v = MLP(net.enc_dim, hidden=MB_HIDDEN, lr=MB_LR, seed=seed)
    vt = MLP(net.enc_dim, hidden=MB_HIDDEN, lr=MB_LR, seed=seed)
    vt.copy_params_from(v)
    roll = np.random.default_rng(seed + 1)
    batch = np.random.default_rng(seed + 2)
    buffer = []
    losses = []           # per-episode FVI regression loss
    curve = []            # (episode, mean_cost, resolution)

    def target_value(b):
        avail = b.available(actions)
        if not avail:
            return 0.0
        return min(lookahead(net, b, a, vt) for a in avail)

    t0 = time.time()
    for i in range(1, episodes + 1):
        c_star = net.ancestral_sample(roll)
        b, executed = Belief(net), set()
        steps = 0
        while not b.is_terminal() and steps < MAX_STEPS:
            buffer.append(b)
            if len(buffer) > MB_BUFCAP:
                buffer.pop(0)
            a = mb_select(net, actions, b, executed, v)
            if a is None:
                break
            b = b.update(reveal_true(a, b, c_star))
            executed.add(a.id)
            steps += 1
        if buffer:
            k = min(MB_BATCH, len(buffer))
            idx = batch.choice(len(buffer), size=k, replace=False)
            sample = [buffer[j] for j in idx]
            X = np.stack([bb.encode() for bb in sample])
            y = np.array([target_value(bb) for bb in sample])
            loss = v.train_step(X, y)
        else:
            loss = 0.0
        losses.append(loss)
        if i % MB_SYNC == 0:
            vt.copy_params_from(v)
        if i % EVAL_EVERY == 0:
            rr = [mb_rollout(net, actions, cs, v) for cs in targets]
            mc = float(np.mean([r[0] for r in rr]))
            res = float(np.mean([1.0 if r[3] else 0.0 for r in rr]))
            curve.append((i, mc, res))
            if verbose:
                print(f"  [MB ] ep {i:5d}/{episodes}  loss={loss:.5f}  "
                      f"eval_cost={mc:.4f}  res={res:.3f}  ({time.time()-t0:.0f}s)",
                      flush=True)
    return v, losses, curve


# ───────────────────────────── ModelFree (DQN) ──────────────────────────────
class QMLP:
    """MLP 44->128->22 with Adam; TD loss on the taken action only (DQN)."""

    def __init__(self, d_in, n_act, hidden=MF_HIDDEN, lr=MF_LR, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, n_act))
        self.b2 = np.zeros(n_act)
        self.lr = lr
        self._m = {k: np.zeros_like(x) for k, x in self._p().items()}
        self._v = {k: np.zeros_like(x) for k, x in self._p().items()}
        self._t = 0

    def _p(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def predict(self, X):
        X = np.atleast_2d(X)
        a1 = np.maximum(X @ self.W1 + self.b1, 0.0)
        return a1 @ self.W2 + self.b2

    def train_step(self, X, act_idx, target):
        X = np.atleast_2d(X)
        act_idx = np.asarray(act_idx, dtype=int)
        target = np.asarray(target, dtype=float)
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        Q = a1 @ self.W2 + self.b2
        n = X.shape[0]
        q_taken = Q[np.arange(n), act_idx]
        dQ = np.zeros_like(Q)
        dQ[np.arange(n), act_idx] = (2.0 / n) * (q_taken - target)
        gW2, gb2 = a1.T @ dQ, dQ.sum(axis=0)
        da1 = dQ @ self.W2.T
        dz1 = da1 * (z1 > 0)
        gW1, gb1 = X.T @ dz1, dz1.sum(axis=0)
        self._adam({"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2})
        return float(np.mean((q_taken - target) ** 2))

    def _adam(self, g, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        for k, p in self._p().items():
            self._m[k] = b1 * self._m[k] + (1 - b1) * g[k]
            self._v[k] = b2 * self._v[k] + (1 - b2) * (g[k] * g[k])
            mhat = self._m[k] / (1 - b1 ** self._t)
            vhat = self._v[k] / (1 - b2 ** self._t)
            p -= self.lr * mhat / (np.sqrt(vhat) + eps)

    def copy_from(self, other):
        self.W1, self.b1 = other.W1.copy(), other.b1.copy()
        self.W2, self.b2 = other.W2.copy(), other.b2.copy()


def avail_mask(belief, actions, executed):
    m = np.zeros(len(actions), dtype=bool)
    for i, a in enumerate(actions):
        if a.id in executed:
            continue
        if any(not belief.resolved(v) for v in a.covers):
            m[i] = True
    return m


def greedy_q_action(q, mask):
    if not mask.any():
        return None
    return int(np.argmax(np.where(mask, q, -np.inf)))


def mf_rollout(net, actions, c_star, q):
    b, executed, cost, steps = Belief(net), set(), 0.0, 0
    while not b.is_terminal() and steps < MAX_STEPS:
        mask = avail_mask(b, actions, executed)
        idx = greedy_q_action(q.predict(b.encode())[0], mask)
        if idx is None:
            break
        a = actions[idx]
        b = b.update(reveal_true(a, b, c_star))
        executed.add(a.id)
        cost += a.cost
        steps += 1
    nres = sum(1 for v in net.observable if b.resolved(v))
    return cost, steps, nres, b.is_terminal()


def train_modelfree(net, actions, targets, episodes, seed, verbose=True):
    n_act = len(actions)
    q = QMLP(net.enc_dim, n_act, seed=seed)
    qt = QMLP(net.enc_dim, n_act, seed=seed)
    qt.copy_from(q)
    roll = np.random.default_rng(seed + 1)
    batch = np.random.default_rng(seed + 2)
    eps_rng = np.random.default_rng(seed + 3)

    phi = np.zeros((MF_BUFCAP, net.enc_dim)); phi2 = np.zeros((MF_BUFCAP, net.enc_dim))
    act = np.zeros(MF_BUFCAP, dtype=int); rew = np.zeros(MF_BUFCAP)
    done = np.zeros(MF_BUFCAP, dtype=bool); nmask = np.zeros((MF_BUFCAP, n_act), dtype=bool)
    size, head, grad = 0, 0, 0
    losses, curve = [], []
    anneal = int(episodes * MF_EPS_FRAC)

    def epsilon(ep):
        if ep >= anneal:
            return MF_EPS_END
        return MF_EPS_START + (MF_EPS_END - MF_EPS_START) * (ep / anneal)

    t0 = time.time()
    for ep in range(1, episodes + 1):
        eps = epsilon(ep)
        c_star = net.ancestral_sample(roll)
        b, executed, steps = Belief(net), set(), 0
        ep_losses = []
        while not b.is_terminal() and steps < MAX_STEPS:
            mask = avail_mask(b, actions, executed)
            if not mask.any():
                break
            phi_b = b.encode()
            if eps_rng.random() < eps:
                valid = np.flatnonzero(mask)
                idx = int(valid[eps_rng.integers(len(valid))])
            else:
                idx = greedy_q_action(q.predict(phi_b)[0], mask)
            a = actions[idx]
            b2 = b.update(reveal_true(a, b, c_star))
            executed2 = executed | {a.id}
            nmsk = avail_mask(b2, actions, executed2)
            term = b2.is_terminal() or (not nmsk.any())
            phi[head] = phi_b; phi2[head] = b2.encode(); act[head] = idx
            rew[head] = -a.cost; done[head] = term; nmask[head] = nmsk
            head = (head + 1) % MF_BUFCAP; size = min(size + 1, MF_BUFCAP)
            b, executed, steps = b2, executed2, steps + 1
            if size >= MF_WARMUP:
                bi = batch.integers(0, size, size=MF_BATCH)
                qn = qt.predict(phi2[bi])
                qn = np.where(nmask[bi], qn, -np.inf)
                mx = np.where(nmask[bi].any(axis=1), qn.max(axis=1), 0.0)
                tgt = rew[bi] + MF_GAMMA * np.where(done[bi], 0.0, mx)
                ep_losses.append(q.train_step(phi[bi], act[bi], tgt))
                grad += 1
                if grad % MF_TARGET_SYNC == 0:
                    qt.copy_from(q)
        losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        if ep % EVAL_EVERY == 0:
            rr = [mf_rollout(net, actions, cs, q) for cs in targets]
            mc = float(np.mean([r[0] for r in rr]))
            res = float(np.mean([1.0 if r[3] else 0.0 for r in rr]))
            curve.append((ep, mc, res))
            if verbose:
                print(f"  [MF ] ep {ep:5d}/{episodes}  eps={eps:.3f}  "
                      f"td_loss={losses[-1]:.5f}  eval_cost={mc:.4f}  res={res:.3f}  "
                      f"({time.time()-t0:.0f}s)", flush=True)
    return q, losses, curve


# ──────────────────────────── per-target records ────────────────────────────
def ci95(x):
    x = np.asarray(x, dtype=float)
    m, sd, n = x.mean(), x.std(ddof=1), len(x)
    h = 1.96 * sd / np.sqrt(n)
    return float(m), float(m - h), float(m + h)


def records_greedy(net, actions, targets):
    pol = GreedyEIG(net, actions)
    out = []
    for cs in targets:
        r = pol.run(Belief(net), cs)
        out.append((r["total_cost"], r["n_actions"], r["n_resolved"], r["s1_met"]))
    return out


def records_random(net, actions, targets, seed):
    out = []
    for ep, cs in enumerate(targets):
        rng = np.random.default_rng(seed * 5_000_011 + ep)
        pol = RandomPolicy(net, actions)
        r = pol.run(Belief(net), cs, rng=rng)
        out.append((r["total_cost"], r["n_actions"], r["n_resolved"], r["s1_met"]))
    return out


def records_mb(net, actions, targets, v):
    return [mb_rollout(net, actions, cs, v) for cs in targets]


def records_mf(net, actions, targets, q):
    return [mf_rollout(net, actions, cs, q) for cs in targets]


# ───────────────────────────────── main ─────────────────────────────────────
def main():
    global TRAIN_EPISODES, OUT, FIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--train-episodes", type=int, default=TRAIN_EPISODES)
    ap.add_argument("--model", type=str, default=None,
                    help="path to an alternate model.json (default: parent model.json)")
    ap.add_argument("--out", type=str, default=None,
                    help="output directory (default: ./results)")
    args = ap.parse_args()
    TRAIN_EPISODES = args.train_episodes
    seed = args.seed
    if args.out:
        OUT = os.path.abspath(args.out)
        FIGS = os.path.join(OUT, "figures")
    os.makedirs(FIGS, exist_ok=True)

    net = BayesianNetwork(args.model) if args.model else BayesianNetwork()
    print(f"cost_model: {net.spec.get('_meta', {}).get('cost_model', {})}", flush=True)
    actions = build_actions(net)
    print(f"Sampling {N} paired targets C* (seed {seed}) ...", flush=True)
    targets = [net.ancestral_sample(np.random.default_rng(seed * 1_000_003 + ep))
               for ep in range(N)]

    # --- static policies ----------------------------------------------------
    print("Evaluating Greedy and Random on the fixed targets ...", flush=True)
    rec = {}
    rec["Greedy"] = records_greedy(net, actions, targets)
    rec["Random"] = records_random(net, actions, targets, seed)
    greedy_cost = float(np.mean([r[0] for r in rec["Greedy"]]))
    random_cost = float(np.mean([r[0] for r in rec["Random"]]))
    print(f"  Greedy={greedy_cost:.4f}  Random={random_cost:.4f}", flush=True)

    # --- learned policies ---------------------------------------------------
    print(f"\nTraining ModelBased (FVI) up to {TRAIN_EPISODES} ep ...", flush=True)
    v, mb_loss, mb_curve = train_modelbased(net, actions, targets, TRAIN_EPISODES, seed)
    print(f"\nTraining ModelFree (DQN) up to {TRAIN_EPISODES} ep ...", flush=True)
    q, mf_loss, mf_curve = train_modelfree(net, actions, targets, TRAIN_EPISODES, seed)

    rec["ModelBased"] = records_mb(net, actions, targets, v)
    rec["ModelFree"] = records_mf(net, actions, targets, q)

    # --- helpers over the learning curves -----------------------------------
    def curve_val(curve, ep):
        for e, mc, _ in curve:
            if e == ep:
                return mc
        return min(curve, key=lambda c: abs(c[0] - ep))[1]

    def reach(curve, thr):
        for e, mc, _ in curve:
            if mc <= thr:
                return e
        return None

    order = ["Greedy", "ModelBased", "ModelFree", "Random"]
    train_eps = {"Greedy": 0, "ModelBased": TRAIN_EPISODES,
                 "ModelFree": TRAIN_EPISODES, "Random": 0}

    # --- table_main.csv -----------------------------------------------------
    with open(os.path.join(OUT, "table_main.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "train_episodes", "mean_cost", "ci95_low",
                    "ci95_high", "mean_actions", "resolution_rate"])
        for pol in order:
            costs = [r[0] for r in rec[pol]]
            acts = [r[1] for r in rec[pol]]
            resr = np.mean([1.0 if r[2] == len(net.observable) else 0.0 for r in rec[pol]])
            m, lo, hi = ci95(costs)
            w.writerow([pol, train_eps[pol], f"{m:.6f}", f"{lo:.6f}", f"{hi:.6f}",
                        f"{np.mean(acts):.4f}", f"{resr:.4f}"])

    # --- table_paired.csv ---------------------------------------------------
    def paired(a, b):
        da = np.array([r[0] for r in rec[a]]); db = np.array([r[0] for r in rec[b]])
        diff = da - db
        m, lo, hi = ci95(diff)
        win = float(np.mean(diff < -TIE_TOL))     # a cheaper than b
        tie = float(np.mean(np.abs(diff) <= TIE_TOL))
        loss = float(np.mean(diff > TIE_TOL))
        return m, lo, hi, win, tie, loss

    with open(os.path.join(OUT, "table_paired.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "mean_diff", "ci95_low", "ci95_high",
                    "win_frac", "tie_frac", "loss_frac"])
        for a, b in [("ModelBased", "Greedy"), ("ModelFree", "Greedy"),
                     ("ModelFree", "ModelBased")]:
            m, lo, hi, win, tie, loss = paired(a, b)
            w.writerow([f"{a}-{b}", f"{m:.6f}", f"{lo:.6f}", f"{hi:.6f}",
                        f"{win:.4f}", f"{tie:.4f}", f"{loss:.4f}"])

    # --- table_efficiency.csv ----------------------------------------------
    with open(os.path.join(OUT, "table_efficiency.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "cost_at_2000ep", "episodes_to_reach_Greedy",
                    "episodes_to_converge", "converged_cost"])
        for pol, curve in [("ModelBased", mb_curve), ("ModelFree", mf_curve)]:
            c2000 = curve_val(curve, MATCHED)
            rg = reach(curve, greedy_cost)
            conv_ep, conv_cost = curve[-1][0], curve[-1][1]
            w.writerow([pol, f"{c2000:.6f}", rg if rg is not None else "never",
                        conv_ep, f"{conv_cost:.6f}"])

    # --- results.csv (per target per policy, converged settings) -----------
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "policy", "total_cost", "n_actions", "n_resolved", "s1_met"])
        for pol in order:
            for ep, r in enumerate(rec[pol]):
                w.writerow([ep, pol, f"{r[0]:.6f}", r[1], r[2], int(bool(r[3]))])

    # --- training_loss.csv --------------------------------------------------
    with open(os.path.join(OUT, "training_loss.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "modelbased_loss", "modelfree_loss"])
        for i in range(TRAIN_EPISODES):
            w.writerow([i + 1, f"{mb_loss[i]:.6e}", f"{mf_loss[i]:.6e}"])

    # ----------------------------------------------------------------- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    COL = {"Greedy": "#d62728", "ModelBased": "#2ca02c",
           "ModelFree": "#1f77b4", "Random": "#7f7f7f"}

    # fig_cost_box
    fig, axp = plt.subplots(figsize=(6.5, 4))
    data = [[r[0] for r in rec[p]] for p in order]
    bp = axp.boxplot(data, tick_labels=order, showmeans=True)
    axp.set_ylabel("total cost per target")
    axp.set_title("Cost distribution by policy (n=1000, full reveal)")
    axp.grid(alpha=0.3, axis="y")
    fig.savefig(os.path.join(FIGS, "fig_cost_box.pdf"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(FIGS, "fig_cost_box.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode"] + order)
        for ep in range(N):
            w.writerow([ep] + [f"{rec[p][ep][0]:.6f}" for p in order])

    # fig_efficiency
    fig, axp = plt.subplots(figsize=(7, 4.2))
    axp.plot([c[0] for c in mb_curve], [c[1] for c in mb_curve], "-o", ms=3,
             color=COL["ModelBased"], label="ModelBased (FVI)")
    axp.plot([c[0] for c in mf_curve], [c[1] for c in mf_curve], "-o", ms=3,
             color=COL["ModelFree"], label="ModelFree (DQN)")
    axp.axhline(greedy_cost, ls="--", color=COL["Greedy"], label=f"Greedy = {greedy_cost:.4f}")
    axp.axhline(random_cost, ls="--", color=COL["Random"], label=f"Random = {random_cost:.4f}")
    axp.axvline(MATCHED, ls=":", color="k", lw=1, label=f"matched budget ({MATCHED})")
    axp.set_xlabel("training episodes"); axp.set_ylabel("eval mean cost (n=1000)")
    axp.set_title("Sample efficiency: eval cost vs training episodes")
    axp.legend(fontsize=8); axp.grid(alpha=0.3)
    fig.savefig(os.path.join(FIGS, "fig_efficiency.pdf"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(FIGS, "fig_efficiency.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "modelbased_cost", "modelfree_cost", "greedy_ref", "random_ref"])
        eps_all = sorted({c[0] for c in mb_curve} | {c[0] for c in mf_curve})
        mbd = {e: c for e, c, _ in mb_curve}; mfd = {e: c for e, c, _ in mf_curve}
        for e in eps_all:
            w.writerow([e, f"{mbd.get(e, ''):.6f}" if e in mbd else "",
                        f"{mfd.get(e, ''):.6f}" if e in mfd else "",
                        f"{greedy_cost:.6f}", f"{random_cost:.6f}"])

    # fig_training_loss (two panels, different scales)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    xs = np.arange(1, TRAIN_EPISODES + 1)
    a1.plot(xs, mb_loss, color=COL["ModelBased"], lw=0.6)
    a1.set_ylabel("FVI regression loss"); a1.set_title("ModelBased (FVI) training loss")
    a1.grid(alpha=0.3)
    a2.plot(xs, mf_loss, color=COL["ModelFree"], lw=0.6)
    a2.set_ylabel("DQN TD loss"); a2.set_xlabel("training episode")
    a2.set_title("ModelFree (DQN) training loss"); a2.grid(alpha=0.3)
    fig.savefig(os.path.join(FIGS, "fig_training_loss.pdf"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # fig_tools (box of tools executed per policy)
    fig, axp = plt.subplots(figsize=(6.5, 4))
    data = [[r[1] for r in rec[p]] for p in order]
    axp.boxplot(data, tick_labels=order, showmeans=True)
    axp.set_ylabel("tools executed per target")
    axp.set_title("Tools executed by policy (n=1000)")
    axp.grid(alpha=0.3, axis="y")
    fig.savefig(os.path.join(FIGS, "fig_tools.pdf"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(FIGS, "fig_tools.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode"] + order)
        for ep in range(N):
            w.writerow([ep] + [rec[p][ep][1] for p in order])

    # --- summary.md ---------------------------------------------------------
    def read_csv(path):
        with open(path) as fh:
            return list(csv.reader(fh))

    def md_table(rows):
        head = rows[0]
        out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
        for r in rows[1:]:
            out.append("| " + " | ".join(r) + " |")
        return "\n".join(out)

    sm = [
        "# Four-policy evaluation — ModelBased vs ModelFree vs Greedy vs Random",
        "",
        "## Settings",
        "",
        f"- Model: 12-variable web model (`model.json`), full reveal, delta = 0 (true model).",
        f"- Cost normalisation = **min-max** (tau, ell each scaled to [0,1] over the 22-tool",
        f"  pool); `c(a) = 0.5*tau_norm + 0.5*ell_norm`, w1 = w2 = 0.5; lambda = 1 (Greedy).",
        f"- Seed = {seed}. N = {N} paired targets C* (same targets for all four policies).",
        f"- Training budget = {TRAIN_EPISODES} episodes for both learned policies;",
        f"  learning-curve checkpoints every {EVAL_EVERY} episodes on the same {N} targets.",
        f"- MLP sizes: ModelBased 44->{MB_HIDDEN}->1 (FVI); ModelFree 44->{MF_HIDDEN}->{len(actions)} (DQN).",
        f"- Exact variable-elimination inference in Greedy and ModelBased (no sampled",
        f"  expectations). ModelFree action-masked for both selection and the TD target.",
        f"- 95% CI = mean +/- 1.96*sd/sqrt(N), N = {N}.",
        "",
        "## Table 1 - main (converged checkpoints for learned policies)",
        "",
        md_table(read_csv(os.path.join(OUT, "table_main.csv"))),
        "",
        "## Table 2 - paired differences (same targets; win = first policy cheaper)",
        "",
        md_table(read_csv(os.path.join(OUT, "table_paired.csv"))),
        "",
        "## Table 3 - sample efficiency",
        "",
        md_table(read_csv(os.path.join(OUT, "table_efficiency.csv"))),
        "",
    ]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(sm))

    print("\n=== DONE ===", flush=True)
    print(f"Greedy={greedy_cost:.4f}  Random={random_cost:.4f}", flush=True)
    print(f"ModelBased conv={mb_curve[-1][1]:.4f}  ModelFree conv={mf_curve[-1][1]:.4f}", flush=True)
    print(f"Wrote outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
