"""model.py - Bayesian network and exact inference.

Loads the reconnaissance Bayesian network from model.json and provides exact
inference (variable elimination) plus ancestral sampling.  No sampling is ever
used to estimate an expectation; VE is exact on this treewidth-2 network.

Implements, from Chapter 3 (formal_model.tex):
  - Definition "Bayesian Network", "Conditional Probability Table",
    "Joint Distribution"            -> BayesianNetwork / factors
  - Definition "Belief Propagation" (exact inference form) -> marginals()
  - ancestral sampling used by Algorithm "Fitted Value Iteration"
    (AncestralSample)              -> ancestral_sample()
"""

from __future__ import annotations

import json
import os
from functools import reduce

import numpy as np

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")
_SUM_TOL = 1e-3  # "assert each row sums to within 0.001 of 1" (user instruction)


class _Factor:
    """A factor over a list of variables with a dense numpy table.

    table has one axis per variable in `vars`, sized by that variable's domain.
    """

    __slots__ = ("net", "vars", "table")

    def __init__(self, net, vars_, table):
        self.net = net
        self.vars = list(vars_)
        self.table = np.asarray(table, dtype=float)

    def restrict(self, evidence):
        """Condition the factor on hard evidence (select the fixed slices)."""
        idx, newvars = [], []
        for v in self.vars:
            if v in evidence:
                idx.append(self.net.vidx[v][evidence[v]])
            else:
                idx.append(slice(None))
                newvars.append(v)
        return _Factor(self.net, newvars, self.table[tuple(idx)])

    def multiply(self, other):
        """Pointwise product over the union of the two variable sets."""
        out_vars = list(self.vars)
        for v in other.vars:
            if v not in out_vars:
                out_vars.append(v)
        a = self._aligned(out_vars)
        b = other._aligned(out_vars)
        return _Factor(self.net, out_vars, a * b)

    def _aligned(self, out_vars):
        """Reshape this factor's table to broadcast over `out_vars`."""
        order = [self.vars.index(v) for v in out_vars if v in self.vars]
        arr = np.transpose(self.table, order)
        shape, i = [], 0
        for v in out_vars:
            if v in self.vars:
                shape.append(arr.shape[i])
                i += 1
            else:
                shape.append(1)
        return arr.reshape(shape)

    def sum_out(self, var):
        axis = self.vars.index(var)
        newvars = [v for v in self.vars if v != var]
        return _Factor(self.net, newvars, self.table.sum(axis=axis))

    def reorder(self, target_vars):
        order = [self.vars.index(v) for v in target_vars]
        return _Factor(self.net, list(target_vars), np.transpose(self.table, order))


class BayesianNetwork:
    """Reconnaissance Bayesian network N = (C, G, Theta) loaded from model.json."""

    def __init__(self, path: str = _MODEL_PATH):
        with open(path, "r", encoding="utf-8") as fh:
            spec = json.load(fh)
        self.spec = spec

        self.variables = [v["id"] for v in spec["variables"]]
        self.domains = {v["id"]: list(v["domain"]) for v in spec["variables"]}
        self.parents = {v["id"]: list(v.get("parents", [])) for v in spec["variables"]}
        self.observable = list(spec["observable"])            # C1..C12
        self.latent = list(spec["latent"])                    # [CS]
        self.vidx = {v: {val: i for i, val in enumerate(dom)}  # value -> index
                     for v, dom in self.domains.items()}
        self.dsize = {v: len(dom) for v, dom in self.domains.items()}
        self.topo = self._topo_order()  # parents-before-children ordering

        # Belief-encoding layout: 44-dim concat of the 12 observable marginals.
        self.enc_slots = {}
        off = 0
        for v in self.observable:
            self.enc_slots[v] = (off, self.dsize[v])
            off += self.dsize[v]
        self.enc_dim = off  # == 44

        # --- Load + validate + normalise every prior and CPT row ---------------
        # "load them, assert each row sums to within 0.001 of 1, and normalise
        #  each row to sum to exactly 1 before use."
        self.cpt = {}        # var -> np.ndarray, shape (parent dims..., |var|)
        self._build_cpts(spec)

        # Precompute one _Factor per node for variable elimination.
        self.factors = [self._node_factor(v) for v in self.variables]

        self._marg_cache: dict = {}

    def _topo_order(self):
        """Kahn topological sort so each node follows its parents."""
        order, seen = [], set()

        def visit(v):
            if v in seen:
                return
            for p in self.parents[v]:
                visit(p)
            seen.add(v)
            order.append(v)

        for v in self.variables:
            visit(v)
        return order

    # ------------------------------------------------------------------ CPTs ---
    def _norm_row(self, row, where):
        row = np.asarray(row, dtype=float)
        s = row.sum()
        assert abs(s - 1.0) <= _SUM_TOL, f"{where}: row sums to {s}, not ~1"
        return row / s

    def _build_cpts(self, spec):
        # Root priors (C1, C2, CS).
        for v, row in spec["priors"].items():
            self.cpt[v] = self._norm_row(row, f"prior[{v}]")

        # Conditional tables.
        for v, entry in spec["cpts"].items():
            pars = entry["parents"]
            table = entry["table"]
            pshape = tuple(self.dsize[p] for p in pars)
            arr = np.zeros(pshape + (self.dsize[v],), dtype=float)
            if len(pars) == 1:
                p0 = pars[0]
                for pval, row in table.items():
                    arr[self.vidx[p0][pval]] = self._norm_row(row, f"CPT[{v}|{pval}]")
            elif len(pars) == 2:
                # key format "P0value|P1value", order given by entry['parents'].
                for key, row in table.items():
                    pv0, pv1 = key.split("|")
                    i0, i1 = self.vidx[pars[0]][pv0], self.vidx[pars[1]][pv1]
                    arr[i0, i1] = self._norm_row(row, f"CPT[{v}|{key}]")
            else:
                raise ValueError(f"{v}: only 0-2 parents supported")
            self.cpt[v] = arr

    def _node_factor(self, v):
        """P(v | parents(v)) as a factor over [parents..., v]."""
        pars = self.parents[v]
        return _Factor(self, pars + [v], self.cpt[v])

    # -------------------------------------------------------------- inference ---
    def query(self, query_vars, evidence):
        """Exact P(query_vars | evidence) by variable elimination.

        Returns a numpy array with one axis per query variable (in the given
        order), normalised to sum to 1.  query_vars must be disjoint from the
        evidence keys.
        """
        factors = []
        for f in self.factors:
            rf = f.restrict(evidence)
            if rf.vars:            # drop pure-constant factors (uniform scalars)
                factors.append(rf)

        qset = set(query_vars)
        hidden = [v for v in self.variables if v not in qset and v not in evidence]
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
        if s <= 0:                 # inconsistent evidence guard (should not occur)
            t = np.ones_like(t)
            s = t.sum()
        return t / s

    def marginals(self, evidence):
        """Exact marginals P(C_k) for ALL 13 variables given hard evidence.

        This is the exact-inference form of Definition "Belief Propagation".
        Cached by the evidence set (beliefs recur heavily across episodes).
        """
        key = frozenset(evidence.items())
        hit = self._marg_cache.get(key)
        if hit is not None:
            return hit
        res = {}
        for v in self.variables:
            if v in evidence:
                arr = np.zeros(self.dsize[v])
                arr[self.vidx[v][evidence[v]]] = 1.0
                res[v] = arr
            else:
                res[v] = self.query([v], evidence)
        self._marg_cache[key] = res
        return res

    # --------------------------------------------------------------- sampling ---
    def ancestral_sample(self, rng: np.random.Generator):
        """Draw a full assignment C* over all 13 variables, parents before
        children (Algorithm 'Fitted Value Iteration', AncestralSample)."""
        assign = {}
        for v in self.topo:               # parents sampled before children
            pars = self.parents[v]
            if not pars:
                probs = self.cpt[v]
            else:
                idx = tuple(self.vidx[p][assign[p]] for p in pars)
                probs = self.cpt[v][idx]
            assign[v] = self.domains[v][rng.choice(len(probs), p=probs)]
        return assign
