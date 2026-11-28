"""policies.py - the three reconnaissance policies.

  - GreedyEIG   (Policy 1): argmax EIG(a,b) - lambda*c(a), stopping rules S1-S4.
  - ApproxValue (Policy 2): one-step lookahead against a learned value function
                            V_hat, trained by fitted value iteration (FVI).
  - Random                : uniform over available, unexecuted actions.

Implements, from Chapter 3 / Chapter 4:
  - Definitions "Normalised Uncertainty", "Tractable EIG", "Greedy EIG Policy"
    + stopping S1-S4                                   -> GreedyEIG
  - Definitions "Approximate Value Function",
    "Approximately Optimal Value Policy",
    Algorithm "Fitted Value Iteration"                 -> ApproxValue / train_fvi
  - the execution rule: never run a tool twice; stop when resolved or A(b) spent
"""

from __future__ import annotations

import numpy as np

from actions import reveal_true, successors
from belief import Belief, RESOLVE_TOL

LAMBDA = 1.0  # exchange rate between information gain and cost (model.json)


# ───────────────────────────── shared helpers ──────────────────────────────
def _norm_uncertainty(net, belief):
    """U_t(C_k) = H(C_k)/log|V_k| for each observable (0 if domain singleton)."""
    U = {}
    for v in net.observable:
        p = belief.marg[v]
        nz = p[p > 0]
        H = -np.sum(nz * np.log(nz))
        Hmax = np.log(net.dsize[v])
        U[v] = float(H / Hmax) if Hmax > 0 else 0.0
    return U


def _run_result(net, belief, executed, cost, steps, eps_resolve):
    """Package a completed run into a record."""
    resolved_vars = [v for v in net.observable if belief.resolved(v)]
    s1 = all(float(belief.marg[v].max()) >= 1.0 - eps_resolve for v in net.observable)
    return {
        "total_cost": cost,
        "n_actions": steps,
        "n_resolved": len(resolved_vars),
        "resolved": len(resolved_vars) == len(net.observable),
        "resolved_vars": resolved_vars,
        "s1_met": s1,
    }


# ───────────────────────────── Policy 1: GreedyEIG ──────────────────────────
class GreedyEIG:
    """Greedy expected-information-gain policy (Definition 'Greedy EIG Policy')."""

    def __init__(self, net, actions, lam=LAMBDA, eps_resolve=1e-9,
                 delta=1e-6, c_max=float("inf")):
        self.net = net
        self.actions = actions
        self.lam = lam
        self.eps_resolve = eps_resolve      # S1 tolerance
        self.delta = delta                  # S2 threshold (>0 keeps runs <= n)
        self.c_max = c_max                  # S3 budget

    def run(self, belief, c_star, **_):
        net, cost, steps = self.net, 0.0, 0
        executed = set()
        while True:
            # S1: full resolution.
            if all(float(belief.marg[v].max()) >= 1.0 - self.eps_resolve
                   for v in net.observable):
                break
            # S3: budget exhausted.
            if cost >= self.c_max:
                break
            unexec = [a for a in self.actions if a.id not in executed]
            if not unexec:                  # S4: tool set exhausted
                break
            U = _norm_uncertainty(net, belief)
            # EIG(a,b) = sum_k M_{a,k} U_k ; net score = EIG - lambda*c(a).
            scored = [(sum(U[v] for v in a.covers) - self.lam * a.cost, a)
                      for a in unexec]
            best_score, best_a = max(scored, key=lambda t: t[0])
            if best_score < self.delta:     # S2: net value below threshold
                break
            revealed = reveal_true(best_a, belief, c_star)
            belief = belief.update(revealed)
            executed.add(best_a.id)
            cost += best_a.cost
            steps += 1
        return _run_result(net, belief, executed, cost, steps, self.eps_resolve)


# ───────────────────────────── Random baseline ──────────────────────────────
class RandomPolicy:
    """Uniform over available, unexecuted actions (A(b) \\ executed)."""

    def __init__(self, net, actions, eps_resolve=1e-9):
        self.net = net
        self.actions = actions
        self.eps_resolve = eps_resolve

    def run(self, belief, c_star, rng=None, **_):
        rng = rng or np.random.default_rng(0)
        net, cost, steps = self.net, 0.0, 0
        executed = set()
        while not belief.is_terminal():
            avail = [a for a in belief.available(self.actions) if a.id not in executed]
            if not avail:
                break
            a = avail[rng.integers(len(avail))]
            belief = belief.update(reveal_true(a, belief, c_star))
            executed.add(a.id)
            cost += a.cost
            steps += 1
        return _run_result(net, belief, executed, cost, steps, self.eps_resolve)


# ───────────────────────────── numpy MLP (V_hat) ────────────────────────────
class MLP:
    """Small one-hidden-layer MLP with Adam, pure numpy.  V_hat: R^44 -> R>=0."""

    def __init__(self, d_in, hidden=64, lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, 1))
        self.b2 = np.zeros(1)
        self.lr = lr
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._t = 0

    def _params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def predict(self, X):
        """Clamp to >=0 (a value is a non-negative expected remaining cost)."""
        X = np.atleast_2d(X)
        a1 = np.maximum(X @ self.W1 + self.b1, 0.0)
        y = (a1 @ self.W2 + self.b2).ravel()
        return np.maximum(y, 0.0)

    def train_step(self, X, target):
        X = np.atleast_2d(X)
        target = np.asarray(target, dtype=float).ravel()
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        y = (a1 @ self.W2 + self.b2).ravel()
        n = X.shape[0]
        dy = (2.0 / n) * (y - target)[:, None]          # dL/dy
        gW2 = a1.T @ dy
        gb2 = dy.sum(axis=0)
        da1 = dy @ self.W2.T
        dz1 = da1 * (z1 > 0)
        gW1 = X.T @ dz1
        gb1 = dz1.sum(axis=0)
        self._adam({"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2})
        return float(np.mean((y - target) ** 2))

    def _adam(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        self._t += 1
        for k, p in self._params().items():
            g = grads[k]
            self._m[k] = beta1 * self._m[k] + (1 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1 - beta2) * (g * g)
            mhat = self._m[k] / (1 - beta1 ** self._t)
            vhat = self._v[k] / (1 - beta2 ** self._t)
            p -= self.lr * mhat / (np.sqrt(vhat) + eps)

    def copy_params_from(self, other):
        self.W1, self.b1 = other.W1.copy(), other.b1.copy()
        self.W2, self.b2 = other.W2.copy(), other.b2.copy()


# ───────────────────────── Policy 2: ApproxValue ────────────────────────────
def _lookahead(net, belief, action, vmodel):
    """c(a) + sum_{b'} P(b'|b,a) V_hat(b'), with V_hat(terminal)=0 (exact sum)."""
    enc, probs, term = successors(net, belief, action)
    vals = vmodel.predict(enc)
    vals = np.where(term, 0.0, vals)
    return action.cost + float(np.sum(probs * vals))


class ApproxValue:
    """Approximately optimal value policy (Definition 'Approximately Optimal
    Value Policy'): argmin over A(b) of the one-step lookahead under V_hat."""

    def __init__(self, net, actions, vmodel, eps_resolve=1e-9):
        self.net = net
        self.actions = actions
        self.vmodel = vmodel
        self.eps_resolve = eps_resolve

    def _select(self, belief, executed, vmodel):
        avail = [a for a in belief.available(self.actions) if a.id not in executed]
        if not avail:
            return None
        return min(avail, key=lambda a: _lookahead(self.net, belief, a, vmodel))

    def run(self, belief, c_star, **_):
        net, cost, steps = self.net, 0.0, 0
        executed = set()
        while not belief.is_terminal():
            a = self._select(belief, executed, self.vmodel)
            if a is None:                   # A(b)\executed exhausted
                break
            belief = belief.update(reveal_true(a, belief, c_star))
            executed.add(a.id)
            cost += a.cost
            steps += 1
        return _run_result(net, belief, executed, cost, steps, self.eps_resolve)


def train_fvi(net, actions, episodes=400, hidden=64, lr=1e-3, sync_every=20,
              batch_size=128, buffer_cap=20000, seed=0, verbose=True,
              loss_out=None):
    """Fitted Value Iteration (Algorithm 'Fitted Value Iteration').

    Rolls out the current policy against ancestral-sampled configurations,
    stores visited beliefs, and regresses V_hat onto Bellman targets
    y(b) = min_a [c(a) + sum_{b'} P(b'|b,a) V_hat_theta-(b')] computed from a
    periodically-synced target network.  Pure numpy; deterministic given seed.
    """
    v = MLP(net.enc_dim, hidden=hidden, lr=lr, seed=seed)
    v_target = MLP(net.enc_dim, hidden=hidden, lr=lr, seed=seed)
    v_target.copy_params_from(v)
    agent = ApproxValue(net, actions, v)

    roll_rng = np.random.default_rng(seed + 1)
    batch_rng = np.random.default_rng(seed + 2)
    buffer = []  # list of Belief visited (store evidence -> cheap to recompute)

    def target_value(b):
        avail = b.available(actions)
        if not avail:
            return 0.0
        return min(_lookahead(net, b, a, v_target) for a in avail)

    for i in range(1, episodes + 1):
        c_star = net.ancestral_sample(roll_rng)
        b = Belief(net)
        executed = set()
        while not b.is_terminal():
            buffer.append(b)
            if len(buffer) > buffer_cap:
                buffer.pop(0)
            a = agent._select(b, executed, v)   # behaviour policy pi_theta
            if a is None:
                break
            b = b.update(reveal_true(a, b, c_star))
            executed.add(a.id)

        # One fitted-value-iteration regression step on a minibatch.
        if buffer:
            k = min(batch_size, len(buffer))
            idx = batch_rng.choice(len(buffer), size=k, replace=False)
            sample = [buffer[j] for j in idx]
            X = np.stack([bb.encode() for bb in sample])
            y = np.array([target_value(bb) for bb in sample])
            loss = v.train_step(X, y)
        else:
            loss = 0.0

        if loss_out is not None:
            loss_out.append((i, float(loss)))
        if i % sync_every == 0:
            v_target.copy_params_from(v)
        if verbose and (i % max(1, episodes // 10) == 0 or i == 1):
            print(f"  [FVI] episode {i:4d}/{episodes}  buffer={len(buffer):5d}  "
                  f"loss={loss:.5f}")

    return v
