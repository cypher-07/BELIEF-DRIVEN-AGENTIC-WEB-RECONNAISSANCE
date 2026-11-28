"""reveal_train.py - train + cache the value-function policies for Study 2.

Models (pickled to _models/, resumable: an existing model is reused):
  * mb_full / mf_full        - Study 1 (full reveal) MB/MF, reproduced
                               bit-for-bit via the FROZEN conditions_common
                               trainers on the true network.
  * mb_reveal / mf_reveal    - MB/MF RETRAINED under the value-dependent reveal
                               model (V1 'silent = no evidence').  MB's kernel
                               carries a silence outcome per covered variable
                               (successors_reveal), so P(o|b,a) includes silence.
  * mb_partial_p / mf_partial_p - MB/MF retrained under Bernoulli partial reveal
                               at probability p (Part B), true network.

All training is deterministic given the seed and matches Study 1's budget,
hyper-parameters and RNG discipline (S1.MB_*, S1.MF_*, seed+1 rollouts,
seed+2 batches, seed+3 epsilon).

    python reveal_train.py --which mb_reveal mf_reveal --episodes 20000
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reveal_common as RC
from reveal_common import (RevealBelief, reveal_report, successors_reveal,
                           successors_partial, successors_full)
import reveal_policies as RP
import conditions_common as C
import eval_rl_comparison as S1
from actions import build_actions

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_models")
MAX_STEPS = RC.MAX_STEPS
EVAL_EVERY = S1.EVAL_EVERY


def _save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def load_model(name):
    with open(os.path.join(MODELS, f"{name}.pkl"), "rb") as fh:
        return pickle.load(fh)


# ─────────────────────── MB under a given reveal kernel ─────────────────────
def _lookahead(net, b, a, vmodel, succ_fn):
    enc, probs, term = succ_fn(net, b, a)
    vals = np.where(term, 0.0, vmodel.predict(enc))
    return a.cost + float(np.sum(probs * vals))


def train_mb_reveal(net, actions, R, episodes, seed, kernel="reveal", p=None,
                    verbose=True, ckpt_path=None):
    """FVI value function trained under the reveal model.

    kernel='reveal' -> psi silence kernel (successors_reveal), V1 execution.
    kernel='partial'-> Bernoulli-p kernel (successors_partial), partial exec.
    Mirrors conditions_common.train_mb (same MLP, Adam, sync, buffer, RNGs)."""
    if kernel == "reveal":
        succ = lambda b, a, m: RC.cached_successors(net, b, a, "reveal", R=R)
    elif kernel == "partial":
        succ = lambda b, a, m: RC.cached_successors(net, b, a, "partial", p=p)
    else:
        raise ValueError(kernel)

    v = S1.MLP(net.enc_dim, hidden=S1.MB_HIDDEN, lr=S1.MB_LR, seed=seed)
    vt = S1.MLP(net.enc_dim, hidden=S1.MB_HIDDEN, lr=S1.MB_LR, seed=seed)
    vt.copy_params_from(v)
    roll = np.random.default_rng(seed + 1)
    batch = np.random.default_rng(seed + 2)
    exec_rng = np.random.default_rng(seed + 11)       # partial-reveal coins
    buffer, losses, curve = [], [], []

    def select(b, executed, vmodel):
        avail = [a for a in b.available(actions) if a.id not in executed]
        if not avail:
            return None
        return min(avail, key=lambda a: _lookahead(net, b, a, vmodel, lambda nn, bb, aa: succ(bb, aa, None)))

    def target_value(b):
        avail = b.available(actions)
        if not avail:
            return 0.0
        return min(_lookahead(net, b, a, vt, lambda nn, bb, aa: succ(bb, aa, None))
                   for a in avail)

    def do_reveal(b, a, c_star):
        if kernel == "reveal":
            return b.update_v1(reveal_report(a, c_star, R))
        rep = {k: c_star[k] for k in a.covers if exec_rng.random() < p}
        return b.update_v1(rep)

    t0 = time.time()
    for i in range(1, episodes + 1):
        c_star = net.ancestral_sample(roll)
        b, executed, steps = RevealBelief(net), set(), 0
        while not b.is_terminal() and steps < MAX_STEPS:
            buffer.append(b)
            if len(buffer) > S1.MB_BUFCAP:
                buffer.pop(0)
            a = select(b, executed, v)
            if a is None:
                break
            b = do_reveal(b, a, c_star)
            executed.add(a.id)
            steps += 1
        if buffer:
            k = min(S1.MB_BATCH, len(buffer))
            idx = batch.choice(len(buffer), size=k, replace=False)
            sample = [buffer[j] for j in idx]
            X = np.stack([bb.encode() for bb in sample])
            y = np.array([target_value(bb) for bb in sample])
            loss = v.train_step(X, y)
        else:
            loss = 0.0
        losses.append(loss)
        if i % S1.MB_SYNC == 0:
            vt.copy_params_from(v)
        if i % max(1, episodes // 20) == 0 or i == 1:
            if verbose:
                print(f"  [MB {kernel}] ep {i:5d}/{episodes} loss={loss:.5f} "
                      f"buf={len(buffer)} ({time.time()-t0:.0f}s)", flush=True)
            # checkpoint the (self-contained) value net so an idle-memory reap
            # leaves a usable, near-converged model instead of losing hours.
            if ckpt_path is not None and i > 1:
                _save(v, ckpt_path)
                with open(ckpt_path + ".ckpt.json", "w") as fh:
                    fh.write('{"ep": %d, "episodes": %d, "loss": %.6f}' %
                             (i, episodes, loss))
    return v, losses, curve


# ─────────────────────── MF under a given reveal execution ──────────────────
def train_mf_reveal(net, actions, R, episodes, seed, kernel="reveal", p=None,
                    verbose=True):
    """DQN over tools trained under the reveal model.  Action-masked selection
    and TD target.  Mirrors conditions_common.train_mf (same QMLP, buffer,
    epsilon schedule, RNG order); only the EXECUTION differs."""
    n_act = len(actions)
    q = S1.QMLP(net.enc_dim, n_act, seed=seed)
    qt = S1.QMLP(net.enc_dim, n_act, seed=seed)
    qt.copy_from(q)
    roll = np.random.default_rng(seed + 1)
    batch = np.random.default_rng(seed + 2)
    eps_rng = np.random.default_rng(seed + 3)
    exec_rng = np.random.default_rng(seed + 11)
    cap, d = S1.MF_BUFCAP, net.enc_dim
    phi = np.zeros((cap, d)); phi2 = np.zeros((cap, d))
    act = np.zeros(cap, dtype=int); rew = np.zeros(cap)
    done = np.zeros(cap, dtype=bool); nmask = np.zeros((cap, n_act), dtype=bool)
    size = head = grad = 0
    losses = []
    anneal = int(episodes * S1.MF_EPS_FRAC)

    def epsilon(ep):
        if ep >= anneal:
            return S1.MF_EPS_END
        return S1.MF_EPS_START + (S1.MF_EPS_END - S1.MF_EPS_START) * (ep / anneal)

    def do_reveal(b, a, c_star):
        if kernel == "reveal":
            return b.update_v1(reveal_report(a, c_star, R))
        rep = {k: c_star[k] for k in a.covers if exec_rng.random() < p}
        return b.update_v1(rep)

    t0 = time.time()
    for ep in range(1, episodes + 1):
        eps = epsilon(ep)
        c_star = net.ancestral_sample(roll)
        b, executed, steps, ep_losses = RevealBelief(net), set(), 0, []
        while not b.is_terminal() and steps < MAX_STEPS:
            mask = S1.avail_mask(b, actions, executed)
            if not mask.any():
                break
            phi_b = b.encode()
            if eps_rng.random() < eps:
                valid = np.flatnonzero(mask)
                idx = int(valid[eps_rng.integers(len(valid))])
            else:
                idx = S1.greedy_q_action(q.predict(phi_b)[0], mask)
            a = actions[idx]
            b2 = do_reveal(b, a, c_star)
            executed2 = executed | {a.id}
            nmsk = S1.avail_mask(b2, actions, executed2)
            term = b2.is_terminal() or (not nmsk.any())
            phi[head] = phi_b; phi2[head] = b2.encode(); act[head] = idx
            rew[head] = -a.cost; done[head] = term; nmask[head] = nmsk
            head = (head + 1) % cap; size = min(size + 1, cap)
            b, executed, steps = b2, executed2, steps + 1
            if size >= S1.MF_WARMUP:
                bi = batch.integers(0, size, size=S1.MF_BATCH)
                qn = qt.predict(phi2[bi])
                qn = np.where(nmask[bi], qn, -np.inf)
                mx = np.where(nmask[bi].any(axis=1), qn.max(axis=1), 0.0)
                tgt = rew[bi] + S1.MF_GAMMA * np.where(done[bi], 0.0, mx)
                ep_losses.append(q.train_step(phi[bi], act[bi], tgt))
                grad += 1
                if grad % S1.MF_TARGET_SYNC == 0:
                    qt.copy_from(q)
        losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        if verbose and (ep % max(1, episodes // 20) == 0 or ep == 1):
            print(f"  [MF {kernel}] ep {ep:5d}/{episodes} eps={eps:.3f} "
                  f"td={losses[-1]:.5f} ({time.time()-t0:.0f}s)", flush=True)
    return q, losses


# ────────────────────────────────── CLI ────────────────────────────────────
def train_one(which, episodes, seed, verbose=True):
    path = os.path.join(MODELS, f"{which}.pkl")
    ckpt_meta = path + ".ckpt.json"
    if os.path.exists(path) and not os.path.exists(ckpt_meta):
        print(f"  [{which}] cached (complete), skipping", flush=True)
        return
    if os.path.exists(ckpt_meta):
        with open(ckpt_meta) as fh:
            print(f"  [{which}] found INCOMPLETE checkpoint ({fh.read().strip()}); "
                  f"retraining from scratch", flush=True)
    net = RC.BayesianNetwork()
    actions = build_actions(net)
    R = RC.reveal_sets(net)
    t0 = time.time()
    if which == "mb_full":
        C.reset_successor_cache()
        v, _, _ = C.train_mb(net, net, actions, episodes, seed, targets=None, verbose=verbose)
        obj = v
    elif which == "mf_full":
        C.reset_successor_cache()
        qd, _, _ = C.train_mf(net, net, actions, episodes, seed, targets=None, verbose=verbose)
        obj = qd
    elif which == "mb_reveal":
        v, loss, _ = train_mb_reveal(net, actions, R, episodes, seed, kernel="reveal", verbose=verbose, ckpt_path=path)
        obj = v
    elif which == "mf_reveal":
        qd, loss = train_mf_reveal(net, actions, R, episodes, seed, kernel="reveal", verbose=verbose)
        obj = qd
    elif which.startswith("mb_partial_"):
        p = float(which.split("_")[-1])
        v, loss, _ = train_mb_reveal(net, actions, R, episodes, seed, kernel="partial", p=p, verbose=verbose, ckpt_path=path)
        obj = v
    elif which.startswith("mf_partial_"):
        p = float(which.split("_")[-1])
        qd, loss = train_mf_reveal(net, actions, R, episodes, seed, kernel="partial", p=p, verbose=verbose)
        obj = qd
    else:
        raise ValueError(which)
    _save(obj, path)
    if os.path.exists(ckpt_meta):          # mark complete: clear the sidecar
        os.remove(ckpt_meta)
    print(f"  [{which}] trained + saved in {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=S1.TRAIN_EPISODES)
    ap.add_argument("--seed", type=int, default=RC.SEED)
    args = ap.parse_args()
    print(f"train: {args.which} episodes={args.episodes} seed={args.seed}", flush=True)
    for which in args.which:
        train_one(which, args.episodes, args.seed)
    print("train_done.", flush=True)


if __name__ == "__main__":
    main()
