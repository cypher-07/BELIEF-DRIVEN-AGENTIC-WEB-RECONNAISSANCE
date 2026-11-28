"""
study4/rl_selectors.py
======================
Ports the simulation's trained **Model-Based** (FVI value net) and **Model-Free**
(DQN Q-net) tool selectors into the real Study-4 reconnaissance loop.

Why a mirror, not a re-encode of the real belief
-------------------------------------------------
The trained models live on the simulation's abstract belief-MDP: a 12-variable
Bayesian network (``simulation result/model.json``), 22 abstract actions, and a
44-dim belief encoding phi(b) = concat of the 12 observable marginals.  Their
weights are tied to *that* network's CPTs, *that* action set's continuous costs
(0.029..0.882, not the real loop's coarse 1/2/3), and point-mass resolution.

So instead of trying to feed them the real ``BeliefState`` (different net object,
different costs, 0.90 threshold), we keep a **sim-side ``Belief`` that mirrors the
real loop's hard-evidence observations**.  Each real step:

    real tool runs  ->  parser yields {Ck: value}  ->  mirror.observe({Ck: value})
    selector.choose(executed)  ->  sim Action  ->  real tool_id  ->  run it ...

Real tools decide *what evidence arrives* and *produce the findings*; the ported
model only decides the *order* tools are tried.  This keeps each model exactly in
its training distribution.

  * MB (``policies.MLP``, V_hat: R^44 -> R>=0):  argmin over available actions of
    the one-step lookahead  c(a) + sum_b' P(b'|b,a) V_hat(b')  (full-reveal
    kernel ``actions.successors``) -- i.e. ``policies.ApproxValue._select``.
  * MF (``eval_rl_comparison.QMLP``, Q: R^44 -> R^22):  masked argmax over Q,
    restricted to available + in-universe + unexecuted actions.

Model files (defaults): ``simulation result/eval/reveal/_models/{mb,mf}_full.pkl``.

Public API:
    sel = make_selector("model_based", universe=[...real tool ids...])
    sel.reset()
    sel.observe({"C1": "WordPress"})      # mirror real evidence
    tool_id = sel.choose(executed_real_ids)   # -> "a7_wappalyzer" or None
"""
from __future__ import annotations

import os
import pickle
import sys
from functools import lru_cache
from typing import Optional

import numpy as np

# ── locate the simulation tree (sibling of the real project root) ────────────
_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)                              # D:\...\LLM - Recon + Scan
_SIM = os.path.join(_ROOT, "simulation result")
_SIM_RESULTS = os.path.join(_SIM, "results")
_MODELS_DIR = os.path.join(_SIM, "eval", "reveal", "_models")

DEFAULT_MB = os.path.join(_MODELS_DIR, "mb_full.pkl")
DEFAULT_MF = os.path.join(_MODELS_DIR, "mf_full.pkl")


def _ensure_sim_on_path() -> None:
    """Make the sim modules importable (model/actions/belief/policies + QMLP).

    Prepended so the sim's own `config`/`model`/etc. win over any same-named
    module in the real tree while these imports resolve.
    """
    for p in (_SIM, _SIM_RESULTS):
        if p not in sys.path:
            sys.path.insert(0, p)


@lru_cache(maxsize=1)
def load_sim():
    """Return (net, actions, Belief_cls) from the simulation tree, cached."""
    _ensure_sim_on_path()
    from model import BayesianNetwork          # sim net loader (reads model.json)
    from actions import build_actions
    from belief import Belief
    net = BayesianNetwork()                     # default path -> model.json
    actions = build_actions(net)
    return net, actions, Belief


# real tool-id prefix (a1..a22) -> full real tool id (a1_whois ..).  Built from
# the real planner's pool so the mapping always tracks belief_driven_planner.
@lru_cache(maxsize=1)
def _simid_to_realid() -> dict[str, str]:
    _ensure_sim_on_path()
    sys.path.insert(0, os.path.join(_ROOT, "Belief Refinement"))
    try:
        from belief_driven_planner import TOOL_ID_TO_NAME
        real_ids = list(TOOL_ID_TO_NAME.keys())
    except Exception:
        # fallback: the canonical 22 ids
        real_ids = [f"a{i}_" for i in range(1, 23)]
    return {rid.split("_", 1)[0]: rid for rid in real_ids}   # "a18" -> "a18_nuclei_generic"


def load_model(path: str):
    """Unpickle a trained MLP (MB) or QMLP (MF).  Needs the sim modules on path
    so the class references (`policies.MLP`, `eval_rl_comparison.QMLP`) resolve."""
    _ensure_sim_on_path()
    import policies                     # noqa: F401  (registers policies.MLP)
    import eval_rl_comparison           # noqa: F401  (registers QMLP + helpers)
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ════════════════════════════════════════════════════════════════════════════
class RLSelector:
    """A trained belief-space tool selector with its own mirrored sim Belief.

    Parameters
    ----------
    kind : "model_based" | "model_free"
    universe : list[str] | None
        Real tool ids the target actually supports; choices are restricted to it.
        None = all 22.
    model_path : str | None
        Override the default pickle path.
    """

    def __init__(self, kind: str, universe: Optional[list[str]] = None,
                 model_path: Optional[str] = None):
        if kind not in ("model_based", "model_free"):
            raise ValueError(f"kind must be model_based|model_free, got {kind!r}")
        self.kind = kind
        self.net, self.actions, self._Belief = load_sim()
        self._simid2real = _simid_to_realid()
        self._real2simid = {v: k for k, v in self._simid2real.items()}

        # restrict to the target universe (as sim action ids, e.g. {"a1","a7"})
        if universe is None:
            self.universe_sim = {a.id for a in self.actions}
        else:
            self.universe_sim = {self._real2simid[r] for r in universe
                                 if r in self._real2simid}

        self.model_path = model_path or (DEFAULT_MB if kind == "model_based"
                                         else DEFAULT_MF)
        self.model = load_model(self.model_path)

        if kind == "model_free":
            from eval_rl_comparison import avail_mask, greedy_q_action
            self._avail_mask = avail_mask
            self._greedy_q = greedy_q_action
        else:
            import policies
            self._policies = policies

        self.reset()

    # ── belief mirror ────────────────────────────────────────────────────────
    def reset(self) -> None:
        self.belief = self._Belief(self.net)        # prior
        self._evidence: dict[str, str] = {}

    def observe(self, observations: dict[str, str]) -> None:
        """Apply the real parser's hard-evidence observations to the mirror.

        Values not in a variable's sim domain are ignored (sim Belief.update
        validates against the net, so this is belt-and-braces)."""
        if not observations:
            return
        clean = {}
        for var, val in observations.items():
            if var in self.net.domains and val in self.net.domains[var]:
                clean[var] = val
        if clean:
            self._evidence.update(clean)
            self.belief = self.belief.update(clean)

    # ── selection ────────────────────────────────────────────────────────────
    def choose(self, executed_real_ids) -> Optional[str]:
        """Return the next real tool id to run, or None to stop.

        `executed_real_ids` is the set of real tool ids already run this scan.
        """
        executed_sim = {self._real2simid[r] for r in executed_real_ids
                        if r in self._real2simid}

        # candidate sim actions: cover an unresolved var, in universe, unexecuted
        cand = [a for a in self.belief.available(self.actions)
                if a.id in self.universe_sim and a.id not in executed_sim]
        if not cand:
            return None

        if self.kind == "model_free":
            q = self.model.predict(self.belief.encode())[0]        # (22,)
            # mask: only candidate actions are selectable
            mask = np.zeros(len(self.actions), dtype=bool)
            cand_ids = {a.id for a in cand}
            for i, a in enumerate(self.actions):
                if a.id in cand_ids:
                    mask[i] = True
            idx = self._greedy_q(q, mask)
            if idx is None:
                return None
            chosen = self.actions[idx]
        else:
            # MB: argmin one-step lookahead under V_hat (full-reveal kernel)
            la = self._policies._lookahead
            chosen = min(cand, key=lambda a: la(self.net, self.belief, a, self.model))

        return self._simid2real.get(chosen.id)


def make_selector(kind: str, universe: Optional[list[str]] = None,
                  model_path: Optional[str] = None) -> RLSelector:
    return RLSelector(kind, universe=universe, model_path=model_path)
