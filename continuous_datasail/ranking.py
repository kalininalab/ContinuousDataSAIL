"""Local-search ordering of the interpolation steps, and the hybrid of local and random.

:func:`~.leakage.rank_operations` scores every operation once against the starting
split and sorts. That is cheap but static: an operation that is expensive against
the DataSAIL split may be cheap once other cycles have been applied. Local search
scores against the *current* split instead and repeatedly takes the cheapest
remaining move.

Nothing about the destination changes. Each entity belongs to exactly one
operation, and a cycle's members are untouched until that cycle fires, so the fold
an entity ends in is fixed by the decomposition. Reordering changes the path
between the two splits, never where it ends.

The cost
--------
Rescoring every remaining operation from scratch at every step would cost about
m * E * n. It is not necessary. Write the leakage numerator as

    num = sum over ordered pairs i != j of  [fold_i != fold_j] * w_i * w_j * M_ij

and keep, for every fold f, the vector of weighted similarity flowing into it:

    S[f] = M @ (w * 1_f)                                  one n-vector per fold

An entity u that moves from fold a to fold b contributes

    g(u) = w_u * ( S[a][u] - w_u * M[u,u] - S[b][u] )

to the change, and an operation's change is the sum of ``g`` over its members plus
a small correction for the pairs whose two ends both move. Both ``a`` and ``b`` are
fixed for the whole run, and so is the correction, so a step costs one column of
``M`` per moved entity to refresh ``S`` and a vectorised sum over the movers:
about |op| * n + E, rather than E * n. A sweep over several thousand entities
completes in a few seconds.

The leakage curve as a by-product
---------------------------------
The denominator does not depend on the folds, so the curve is the cumulative sum
of the applied deltas. No n-by-n evaluation is needed anywhere in the walk, and
the minimum is therefore located exactly rather than on a sampled grid.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .apply import apply_cycle
from .graph import Operation
from .leakage import leakage


@dataclass
class LocalSearchResult:
    """An ordering of the operations, the curve it produces, and how good it is.

    Attributes
    ----------
    operations : list of (Operation, float)
        The operations in the order chosen, each paired with the change in leakage
        it caused at the moment it was applied.
    ks, leakages : list
        The full leakage curve, one point per applied operation, starting at k=0.
    k_star : int
        Number of operations at the minimum of the curve.
    report : dict
        See :func:`describe`.
    """
    operations: List[Tuple[Operation, float]]
    ks: List[int]
    leakages: List[float]
    k_star: int
    report: Dict[str, float] = field(default_factory=dict)


class _DeltaEngine:
    """Incremental bookkeeping for the leakage change of every pending operation.

    Holds the per-fold similarity sums ``S`` and refreshes them as operations are
    applied, so the delta of every remaining operation is available at any moment
    for the cost of a vectorised sum over the entities that still have to move.
    """

    def __init__(self, strata_cycles, start_split, end_split, names, metric, weights=None):
        self.names = list(names)
        self.metric = metric
        self.pos = {n: i for i, n in enumerate(self.names)}
        n = len(self.names)
        self.w = (np.ones(n) if weights is None
                  else np.array([weights.get(x, 1.0) for x in self.names], dtype=float))

        # Flatten the operations and record, for every entity that moves, which
        # operation carries it and the two folds it travels between. Both are
        # fixed for the whole run: a cycle's members are untouched until it fires.
        self.ops: List[Operation] = []
        mover, op_of, a_of, b_of = [], [], [], []
        for cycles, leftover in strata_cycles.values():
            for cycle in cycles:
                oid = len(self.ops)
                self.ops.append(cycle)
                for i, name in enumerate(cycle):
                    nxt = cycle[(i + 1) % len(cycle)]
                    mover.append(self.pos[name]); op_of.append(oid)
                    a_of.append(start_split[name]); b_of.append(start_split[nxt])
            for name in leftover:
                oid = len(self.ops)
                self.ops.append((name,))
                mover.append(self.pos[name]); op_of.append(oid)
                a_of.append(start_split[name]); b_of.append(end_split[name])

        self.n_ops = len(self.ops)
        self.mover = np.array(mover, dtype=int)
        self.op_of = np.array(op_of, dtype=int)

        folds = np.array([start_split[x] for x in self.names])
        self.fold_names = sorted(set(folds.tolist()) | set(end_split.values()))
        self.fold_id = {f: i for i, f in enumerate(self.fold_names)}
        self.a_id = np.array([self.fold_id[f] for f in a_of], dtype=int)
        self.b_id = np.array([self.fold_id[f] for f in b_of], dtype=int)

        # S[f] = M @ (w * 1_f): weighted similarity from every entity into fold f.
        self.S = np.vstack([metric @ (self.w * (folds == f)) for f in self.fold_names])
        self.diag = np.diag(metric).copy()

        # Denominator of Eq. (1); constant, because it does not involve the folds.
        self.den = float(self.w @ metric @ self.w - self.w.sum())

        # Pairs whose two ends both move are mis-scored by the per-entity formula,
        # which sees the partner's old fold. The correction is a |op| x |op| block
        # and does not depend on S, so it is computed once.
        self.corr = np.zeros(self.n_ops)
        for oid, op in enumerate(self.ops):
            if len(op) < 2:
                continue
            idx = np.array([self.pos[x] for x in op])
            sel = self.op_of == oid
            a = self.a_id[sel]; b = self.b_id[sel]
            block = metric[np.ix_(idx, idx)] * np.outer(self.w[idx], self.w[idx])
            np.fill_diagonal(block, 0.0)
            same_bb = (b[:, None] != b[None, :]).astype(float)
            same_aa = (a[:, None] != a[None, :]).astype(float)
            same_ba = (b[:, None] != a[None, :]).astype(float)
            self.corr[oid] = float((block * (same_bb + same_aa - 2 * same_ba)).sum())

        self.done = np.zeros(self.n_ops, dtype=bool)
        self.split = dict(start_split)
        self.end_split = end_split

    def deltas(self) -> np.ndarray:
        """Change in leakage each pending operation would cause right now."""
        u = self.mover
        g = self.w[u] * (self.S[self.a_id, u] - self.w[u] * self.diag[u] - self.S[self.b_id, u])
        d = np.bincount(self.op_of, weights=g, minlength=self.n_ops)
        out = (2.0 * d + self.corr) / self.den
        out[self.done] = np.inf
        return out

    def apply(self, oid: int) -> None:
        """Apply one operation: move its entities and refresh the fold sums."""
        sel = np.flatnonzero(self.op_of == oid)
        for j in sel:
            u = self.mover[j]
            col = self.w[u] * self.metric[:, u]
            self.S[self.a_id[j]] -= col
            self.S[self.b_id[j]] += col
        self.split = apply_cycle(self.split, self.ops[oid], self.end_split)
        self.done[oid] = True


def _walk(engine: _DeltaEngine, order: Optional[List[int]] = None,
          candidates: Optional[int] = None, rng=None):
    """Walk the operations, greedily or in a given order, recording the curve."""
    picks, deltas = [], []
    for step in range(engine.n_ops):
        if order is not None:
            oid = order[step]
            d = engine.deltas()[oid]
        else:
            d_all = engine.deltas()
            if candidates is None or candidates >= int((~engine.done).sum()):
                oid = int(np.argmin(d_all))
            else:
                pool = np.flatnonzero(~engine.done)
                sample = rng.choice(pool, size=candidates, replace=False)
                oid = int(sample[np.argmin(d_all[sample])])
            d = d_all[oid]
        engine.apply(oid)
        picks.append(oid)
        deltas.append(float(d))
    return picks, deltas


def describe(ks, leakages, k_star, start_split, split_star, names) -> Dict[str, float]:
    """Summarise an interpolation: how much lower, and how much more random.

    The claim being made about the split at the minimum is two-sided, so both
    sides are reported.

    Returns
    -------
    dict
        ``k_star``, ``n_operations``; ``L_start``, ``L_min``, ``L_end``;
        ``dip`` (L_min - L_start, negative when the curve really dips below the
        starting split); ``position`` (that dip as a fraction of the endpoint gap,
        so -0.04 means 4% of the range *below* the starting split); and
        ``dip_pct_of_start`` (the same dip as a percentage of the starting
        leakage, which stays meaningful when the two endpoints happen to be
        close); and ``randomisation``, the fraction of entities whose fold
        differs from the starting split, i.e. how much more random it is.
    """
    L0, L1, Lm = leakages[0], leakages[-1], leakages[k_star]
    rng_ = L1 - L0
    moved = sum(1 for x in names if split_star[x] != start_split[x])
    return {
        "k_star": int(k_star), "n_operations": int(ks[-1]),
        "L_start": float(L0), "L_min": float(Lm), "L_end": float(L1),
        "dip": float(Lm - L0),
        "position": float((Lm - L0) / rng_) if abs(rng_) > 1e-12 else float("nan"),
        "dip_pct_of_start": float(100.0 * (Lm - L0) / L0) if L0 else 0.0,
        "randomisation": float(moved / len(names)),
    }


def local_search(
        strata_cycles: Dict,
        start_split: Dict[str, str],
        end_split: Dict[str, str],
        names: List[str],
        metric: np.ndarray,
        weights: Optional[Dict[str, float]] = None,
        candidates: Optional[int] = None,
        seed: Optional[int] = None,
        epsilon: Optional[float] = None,
        patience: Optional[int] = None,
) -> LocalSearchResult:
    """Order the operations by repeated local search, and report where the dip is.

    Parameters
    ----------
    strata_cycles : dict
        Key -> ``(cycles, leftover)``, as returned by :func:`~.graph.decompose`.
    start_split, end_split : dict
        Entity name -> fold at each endpoint.
    names : list of str
        Entities, in the same order as the rows of ``metric``.
    metric : numpy.ndarray
        Square similarity matrix.
    weights : dict, optional
        Entity name -> weight.
    candidates : int, optional
        Sample this many pending operations per step instead of examining all of
        them. ``None`` (the default) is exact. Sampling is not required for speed, as the
        incremental bookkeeping makes the exact walk inexpensive, but it is useful
        for generating diverse runs. With 64 candidates the chance of missing the
        best 5% of pending operations at a step is 0.95**64, about 4%.
    seed : int, optional
        Seed for ``candidates`` sampling.
    epsilon : float, optional
        Early exit: stop once the curve's improvement over ``patience`` steps falls
        below ``epsilon * |L_end - L_start|``, and fill the rest of the order
        arbitrarily from what is left. The exact walk is inexpensive, so this is
        mainly of use on very large problems. ``k_star`` is always the true
        minimum of the walk, not the point at which this rule fired.
    patience : int, optional
        Window for ``epsilon``. Defaults to ``max(10, 1% of operations)``.

    Returns
    -------
    LocalSearchResult
    """
    rng = np.random.default_rng(seed)
    engine = _DeltaEngine(strata_cycles, start_split, end_split, names, metric, weights)
    L0 = leakage(start_split, names, metric, weights)

    picks, deltas = [], []
    patience = patience or max(10, engine.n_ops // 100)
    best, since = L0, 0
    cur = L0
    for _ in range(engine.n_ops):
        d_all = engine.deltas()
        if candidates is None or candidates >= int((~engine.done).sum()):
            oid = int(np.argmin(d_all))
        else:
            pool = np.flatnonzero(~engine.done)
            sample = rng.choice(pool, size=candidates, replace=False)
            oid = int(sample[np.argmin(d_all[sample])])
        d = float(d_all[oid])
        engine.apply(oid)
        picks.append(oid); deltas.append(d)
        cur += d
        if epsilon is not None:
            if cur < best - epsilon * abs(L0):
                best, since = cur, 0
            else:
                since += 1
                if since >= patience:
                    # Fill the tail in arbitrary order; the curve past here is not
                    # the point of an early exit.
                    for rest in np.flatnonzero(~engine.done):
                        d_rest = float(engine.deltas()[rest])
                        engine.apply(int(rest))
                        picks.append(int(rest)); deltas.append(d_rest)
                    break

    ks = list(range(len(picks) + 1))
    leakages = [L0]
    for d in deltas:
        leakages.append(leakages[-1] + d)
    k_star = int(np.argmin(leakages))

    ordered = [(engine.ops[o], d) for o, d in zip(picks, deltas)]
    from .apply import apply_k_cycles
    split_star = apply_k_cycles(start_split, ordered, end_split, k_star)
    report = describe(ks, leakages, k_star, start_split, split_star, names)
    return LocalSearchResult(ordered, ks, leakages, k_star, report)


def rank_operations_local(
        strata_cycles: Dict,
        start_split: Dict[str, str] = None,
        end_split: Dict[str, str] = None,
        names: List[str] = None,
        metric: np.ndarray = None,
        weights: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
        candidates: Optional[int] = None,
):
    """Local-search ordering, with the signature the other rankers use.

    See :func:`local_search` for what it does and :func:`local_search` itself when
    the curve and the report are wanted rather than only the order.
    """
    return local_search(strata_cycles, start_split, end_split, names, metric,
                        weights=weights, candidates=candidates, seed=seed).operations


def hybrid_search(
        strata_cycles: Dict,
        start_split: Dict[str, str],
        end_split: Dict[str, str],
        names: List[str],
        metric: np.ndarray,
        weights: Optional[Dict[str, float]] = None,
        candidates: Optional[int] = None,
        seed: Optional[int] = None,
        epsilon: Optional[float] = None,
        patience: Optional[int] = None,
        base: str = "local",
) -> LocalSearchResult:
    """Local search down to the minimum, then random order to the end.

    Two phases. The first descends by local search to a new optimum, the split at
    the minimum of the curve, which has lower leakage than the starting split
    while a substantial fraction of the entities have already moved. The second
    interpolates from that optimum to the end split in random order.

    ``k_star`` marks the switch between the two phases and identifies the optimum.

    Parameters are as :func:`local_search`; ``seed`` also seeds the shuffle of the
    tail. ``base`` selects the ranker used for the descent: ``"local"`` rescores at
    every step, ``"leakage"`` scores once against the starting split. On sparse
    similarity matrices the two locate the same optimum, and ``"leakage"`` is
    cheaper.

    Returns
    -------
    LocalSearchResult
        With the hybrid ordering and the curve it actually produces, which past
        ``k_star`` is the random climb rather than the greedy continuation.
    """
    if base == "local":
        first_ops = local_search(strata_cycles, start_split, end_split, names, metric,
                                 weights=weights, candidates=candidates, seed=seed,
                                 epsilon=epsilon, patience=patience).operations
    elif base == "leakage":
        from .leakage import rank_operations
        first_ops = rank_operations(strata_cycles, start_split, end_split, names,
                                    metric, weights)
    else:
        raise ValueError(f"Unknown base: {base!r}. Use 'local' or 'leakage'.")

    ks0, lk0 = leakage_trace(first_ops, start_split, end_split, names, metric, weights)
    k_star = int(np.argmin(lk0))

    engine = _DeltaEngine(strata_cycles, start_split, end_split, names, metric, weights)
    index = {op: i for i, op in enumerate(engine.ops)}
    head = [index[op] for op, _ in first_ops[:k_star]]
    rng = np.random.default_rng(seed)
    tail = [i for i in range(engine.n_ops) if i not in set(head)]
    rng.shuffle(tail)

    picks, deltas = _walk(engine, order=head + tail)
    L0 = leakage(start_split, names, metric, weights)
    leakages = [L0]
    for d in deltas:
        leakages.append(leakages[-1] + d)
    ks = list(range(len(picks) + 1))

    ordered = [(engine.ops[o], d) for o, d in zip(picks, deltas)]
    from .apply import apply_k_cycles
    split_star = apply_k_cycles(start_split, ordered, end_split, k_star)
    report = describe(ks, leakages, k_star, start_split, split_star, names)
    return LocalSearchResult(ordered, ks, leakages, k_star, report)


def rank_operations_hybrid(
        strata_cycles: Dict,
        start_split: Dict[str, str] = None,
        end_split: Dict[str, str] = None,
        names: List[str] = None,
        metric: np.ndarray = None,
        weights: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
        candidates: Optional[int] = None,
        epsilon: Optional[float] = None,
):
    """Hybrid ordering, with the signature the other rankers use."""
    return hybrid_search(strata_cycles, start_split, end_split, names, metric,
                         weights=weights, candidates=candidates, seed=seed,
                         epsilon=epsilon).operations


def leakage_trace(ranked, start_split, end_split, names, metric, weights=None):
    """Leakage after each step of a given ordering, without any n-by-n evaluation.

    Uses the same incremental bookkeeping as the local-search rankers, so the
    curve of any ordering, including one produced by
    :func:`~.leakage.rank_operations` or a shuffle, costs no more than the walk
    itself. This is what makes two orderings directly comparable.

    Parameters
    ----------
    ranked : sequence
        Operations in the order to be walked. Accepts either the
        ``(operation, delta)`` pairs the rankers return or bare operations.
    start_split, end_split : dict
        Entity name -> fold at each endpoint.
    names : list of str
        Entities, in the same order as the rows of ``metric``.
    metric : numpy.ndarray
        Square similarity matrix.
    weights : dict, optional
        Entity name -> weight.

    Returns
    -------
    (list of int, list of float)
        The number of operations applied and the leakage at each of those points,
        starting from k = 0.
    """
    ops = [r[0] if (isinstance(r, tuple) and len(r) == 2 and isinstance(r[1], (int, float)))
           else r for r in ranked]
    cycles = [o for o in ops if len(o) > 1]
    leftover = [o[0] for o in ops if len(o) == 1]
    engine = _DeltaEngine({(1, 1): (cycles, leftover)}, start_split, end_split,
                          names, metric, weights)
    index = {op: i for i, op in enumerate(engine.ops)}
    _, deltas = _walk(engine, order=[index[op] for op in ops])
    leakages = [leakage(start_split, names, metric, weights)]
    for d in deltas:
        leakages.append(leakages[-1] + d)
    return list(range(len(deltas) + 1)), leakages
