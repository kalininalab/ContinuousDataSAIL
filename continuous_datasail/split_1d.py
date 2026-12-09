"""One-dimensional continuous splitting: the main entry points.

A 1-D split assigns folds to single entities, molecules or proteins, rather
than to pairs. Given two such splits of the same entities, this module produces
a family of splits lying between them.

:func:`continuous_split_1D` reads both endpoints from disk.
:func:`eulerian_continuous_split_1D` reads only the start and generates the end
itself, as a random split with the same fold sizes, which removes the leftovers
from the decomposition and keeps the fold sizes fixed along the whole sweep.
"""
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .apply import apply_k_cycles, generate_split, generate_split_linear
from .clustering import build_similarity_dataset, cluster_within_groups
from .graph import build_split_graph, decompose, decompose_by_stratum, random_split_like
from .leakage import leakage_pairwise, rank_operations, rank_operations_random
from .loaders import load_all_rows, load_fold_labels
from .plots import plot_leakage_curve, plot_leakage_curves
from .ranking import hybrid_search, local_search


def continuous_split_1D(
    start_dir: Path,
    end_dir: Path,
    out_dir: Path,
    datatype: str,
    id_col: str,
    value_col: str,
    percentages: List[float],
    similarity: str = "ecfp",
    folds: Optional[List[str]] = None,
    plots: bool = True,
    curve: bool = True,
    weights: Optional[Dict[str, float]] = None,
    num_clusters: Optional[int] = None,
    ranking_method: str = "leakage",
    ranking_seed: Optional[int] = None,
    cache_path: Optional[Path] = None,
    k_method: str = "leakage",
    dataset=None,
    strata: Optional[Dict[str, object]] = None,
    strata_col: Optional[str] = None,
    require_eulerian: bool = False,
    balanced_budget: bool = False,
    candidates: Optional[int] = None,
    ranking_epsilon: Optional[float] = None,
    hybrid_base: str = "local",
) -> pd.DataFrame:
    """Interpolate between two one-dimensional splits of the same entities.

    Reads both endpoints, builds the fold-transition graph, decomposes it into
    cycles, ranks those cycles, and writes out one split per requested
    percentage.

    Parameters
    ----------
    start_dir : Path
        Split to interpolate **from**, one file per fold. Usually the
        leakage-minimised DataSAIL split.
    end_dir : Path
        Split to interpolate **to**, over exactly the same entities. Usually a
        random or identity-based split.
    out_dir : Path
        Where to write the results. Created if missing.
    datatype : str
        DataSAIL data type: ``"M"`` for molecules, ``"P"`` for proteins.
    id_col : str
        Column holding the entity identifier.
    value_col : str
        Column holding the entity itself: a SMILES string or a sequence.
    percentages : list of float
        Requested positions along the interpolation, **on a 0 to 100 scale**.
        ``[0, 10, ..., 100]``, not ``[0, 0.1, ..., 1]``. Passing fractions is
        accepted but means "the first one percent of the interpolation", which
        produces a set of near-identical splits.
    similarity : str, default "ecfp"
        Similarity measure: ``"ecfp"`` for molecules, ``"diamond"`` for proteins.
    folds : list of str, optional
        Fold names to look for. Defaults to ``["train", "val", "test"]``. Pass
        ``["train", "test"]`` for a two-fold split.
    plots : bool, default True
        Write a t-SNE plot of each interpolated split, via DataSAIL.
    curve : bool, default True
        Write ``leakage_vs_k.png``, the leakage curve of the whole sweep.
    weights : dict, optional
        Entity name -> weight. Defaults to the number of rows each entity
        occupies, which makes Eq. (1) range over rows rather than entities.
    num_clusters : int, optional
        Group entities into roughly this many clusters before interpolating,
        to make large datasets tractable. ``None`` interpolates over entities.
    ranking_method : {"leakage", "random", "local", "hybrid"}, default "leakage"
        How to order the operations. ``"leakage"`` scores every operation once
        against the starting split and sorts. ``"local"`` rescores against the
        current split at every step and takes the cheapest remaining move, which
        finds a deeper dip. ``"hybrid"`` descends to that minimum and then
        emits a sweep from it: with ``"hybrid"`` the ``pct_*`` folders run from
        the optimum to the end split in random order, so ``pct_0`` is the optimum
        rather than the starting split. ``"random"`` shuffles.
    ranking_seed : int, optional
        Seed for ``ranking_method="random"``.
    cache_path : Path, optional
        Pickle the similarity matrix here and reuse it on later runs. The file
        is about ``n**2 * 8`` bytes; prefer ``dataset`` when several runs share
        one process.
    k_method : {"leakage", "linear"}, default "leakage"
        How to turn a percentage into a number of operations. ``"leakage"``
        binary-searches for the target leakage; ``"linear"`` takes that
        fraction of the operation list. See :func:`~.apply.generate_split`.
    dataset : datasail DataSet, optional
        Pre-built similarity dataset, skipping ``build_similarity_dataset``
        entirely.
    strata : dict, optional
        Entity name -> class. Restricts the decomposition to monochromatic
        cycles, which holds the (stratum x fold) table fixed along the sweep.
        See :func:`~.graph.decompose_by_stratum`.
    strata_col : str, optional
        Column to read the classes from, when ``strata`` is not given directly.
    require_eulerian : bool, default False
        Raise when the decomposition contains any leftover, i.e. when fold
        sizes (or stratum proportions) would drift along the sweep.
    balanced_budget : bool, default False
        Passed to :func:`~.clustering.cluster_within_groups`. Needed for
        ``require_eulerian`` to hold when ``num_clusters`` is also set.
    candidates : int, optional
        For ``"local"`` and ``"hybrid"``: sample this many pending operations per
        step instead of examining all of them. ``None`` is exact and is usually
        fast enough; sampling is mainly useful for generating diverse runs.
    ranking_epsilon : float, optional
        For ``"local"`` and ``"hybrid"``: early exit once the curve flattens. See
        :func:`~.ranking.local_search`.
    hybrid_base : {"local", "leakage"}, default "local"
        For ``"hybrid"``: which ranker locates the optimum. On sparse similarity
        matrices both reach the same one and ``"leakage"`` is cheaper.

    Returns
    -------
    pandas.DataFrame
        One row per requested percentage, also written to
        ``out_dir/leakage_summary.csv``, with columns:

        ``percentage_requested``
            What was asked for, 0-100.
        ``percentage_achieved``
            Where the split landed, as a fraction 0-1 of the way between the
            endpoint leakages.
        ``leakage``
            Total leakage of this split.
        ``k``, ``n_operations``
            Operations applied, out of the whole decomposition.
        ``leakage_train-test``, ``leakage_train-val``, ``leakage_val-test``
            Per-fold-pair leakage. These sum to ``leakage``.

    Notes
    -----
    Output layout::

        out_dir/
            leakage_summary.csv
            leakage_vs_k.png        (curve=True)
            pct_0/train.csv  val.csv  test.csv
            pct_10/...
            ...
            optimum/train.csv  val.csv  test.csv   (local/hybrid only)
            ranking_report.csv                     (local/hybrid only)
            leakage_trace.csv                      (local/hybrid only)

    ``optimum/`` holds the split at the minimum of the leakage curve. Under
    ``"local"`` that minimum rarely coincides with a requested percentage, so it
    is written separately; under ``"hybrid"`` it is where the emitted sweep
    begins and therefore equals ``pct_0``.

    Each ``pct_*`` directory holds the original rows, re-partitioned. Every
    column of the input survives.

    Fold sizes stay constant along the sweep only when the two endpoints give
    each fold the same number of entities. Otherwise the decomposition contains
    leftovers, which change fold sizes as they are applied.
    :func:`eulerian_continuous_split_1D` removes that failure mode by
    constructing the end split instead of reading it.
    """
    from datasail.report import save_t_sne

    folds = folds or ["train", "val", "test"]
    start_dir, end_dir, out_dir = Path(start_dir), Path(end_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(percentages) > 1 and all(p <= 1 for p in percentages):
        print("  WARNING: every requested percentage is <= 1. percentages is on a 0-100 "
              "scale, so this explores only the first 1% of the interpolation and the "
              "resulting splits will be nearly identical. Did you mean "
              f"{[p * 100 for p in percentages]}?")

    start_points, label_start = load_fold_labels(start_dir, id_col, value_col, folds)
    end_points, label_end = load_fold_labels(end_dir, id_col, value_col, folds)
    assert set(start_points) == set(end_points), "start_dir and end_dir must cover the same entities"
    points = start_points

    # Anchor on the starting split's rows. Both endpoints cover the same
    # entities (asserted above), so this is the complete row set, and the
    # interpolated splits are written by re-partitioning it -- no input row can
    # be invented or lost. Taking the union instead would be unsafe: a float
    # column written out by one pandas call and read back by another can differ
    # in its last bit, so drop_duplicates() keeps both copies and the emitted
    # splits end up with more rows than the input.
    all_rows = load_all_rows(start_dir, folds)

    if strata is None and strata_col is not None:
        strata = (all_rows.drop_duplicates(subset=id_col)
                          .set_index(id_col)[strata_col].to_dict())

    if weights is None:
        weights = all_rows[id_col].value_counts().to_dict()
    if dataset is None:
        dataset = build_similarity_dataset(datatype, points, similarity=similarity, cache_path=cache_path)
    names, metric = dataset.cluster_names, dataset.cluster_similarity

    if num_clusters is not None and num_clusters < len(names):
        (interp_names, cluster_map, interp_metric, interp_weights,
         interp_label_start, interp_label_end, interp_strata) = cluster_within_groups(
             names, metric, label_start, label_end, total_clusters=num_clusters,
             entity_weights=weights, strata=strata, balanced_budget=balanced_budget,
             )
    else:
        cluster_map = {n: n for n in names}
        interp_names, interp_metric, interp_weights = names, metric, weights
        interp_label_start, interp_label_end = label_start, label_end
        interp_strata = strata

    # --- Restore-dropped-rows guard: whatever entities disappear during dataset
    # construction (e.g. duplicate-molecule collapsing), map them back onto a
    # surviving structural duplicate so no input row is silently lost downstream.
    dropped_ids = set(points) - set(names)
    restore_map = {}
    if dropped_ids:
        if datatype == "M":
            from rdkit import Chem

            def canon_key(smiles):
                mol = Chem.MolFromSmiles(smiles)
                return Chem.MolToInchi(mol) if mol is not None else smiles
        else:
            def canon_key(value):
                return value  # exact-value grouping for non-molecule datatypes

        key_to_survivor = {}
        for n in names:
            key_to_survivor.setdefault(canon_key(points[n]), n)
        for did in dropped_ids:
            key = canon_key(points[did])
            if key in key_to_survivor:
                restore_map[did] = key_to_survivor[key]
        print(f"Restoring {len(restore_map)}/{len(dropped_ids)} dropped entities via structural duplicates "
              f"({len(dropped_ids) - len(restore_map)} had no surviving duplicate; falling back to start label)")

    # Without strata the whole graph is one colour class, under an arbitrary key;
    # with strata each class is decomposed on its own so cycles stay monochromatic.
    if interp_strata is None:
        strata_cycles = {(1, 1): decompose(
            build_split_graph(interp_label_start, interp_label_end, interp_names))}
    else:
        strata_cycles = decompose_by_stratum(
            interp_label_start, interp_label_end, interp_names, interp_strata)

    n_cycles = sum(len(c) for c, _ in strata_cycles.values())
    n_left = sum(len(l) for _, l in strata_cycles.values())
    print(f"  decomposition: {n_cycles} cycle(s), {n_left} leftover(s) "
          f"over {len(strata_cycles)} colour class(es)"
          + ("" if n_left else " -- fold sizes stay constant along the sweep"))
    if require_eulerian and n_left:
        raise ValueError(
            f"{n_left} leftover singleton(s): the transition graph is not balanced, so fold "
            f"sizes (or stratum proportions) drift along the sweep. With num_clusters set this "
            f"is expected unless balanced_budget=True, because per-fold ENTITY counts match but "
            f"per-fold CLUSTER counts need not.")

    search = None
    sweep_start = interp_label_start
    if ranking_method == "leakage":
        ranked = rank_operations(strata_cycles, interp_label_start, interp_label_end,
                                 interp_names, interp_metric, interp_weights)
    elif ranking_method == "random":
        ranked = rank_operations_random(strata_cycles, interp_label_start, interp_label_end,
                                        interp_names, interp_metric, interp_weights, seed=ranking_seed)
    elif ranking_method == "local":
        search = local_search(strata_cycles, interp_label_start, interp_label_end,
                              interp_names, interp_metric, weights=interp_weights,
                              candidates=candidates, seed=ranking_seed,
                              epsilon=ranking_epsilon)
        ranked = search.operations
    elif ranking_method == "hybrid":
        search = hybrid_search(strata_cycles, interp_label_start, interp_label_end,
                               interp_names, interp_metric, weights=interp_weights,
                               candidates=candidates, seed=ranking_seed,
                               epsilon=ranking_epsilon, base=hybrid_base)
        # The descent to the optimum is a means, not a result. The emitted sweep
        # starts at that optimum and interpolates from it to the end split in
        # random order, so pct_0 is the optimum and pct_100 is the end split.
        sweep_start = apply_k_cycles(interp_label_start, search.operations,
                                     interp_label_end, search.k_star)
        ranked = search.operations[search.k_star:]
    else:
        raise ValueError(f"Unknown ranking_method: {ranking_method!r}. "
                         f"Use 'leakage', 'random', 'local' or 'hybrid'.")

    if search is not None:
        r = search.report
        print(f"  {ranking_method}: minimum at k={r['k_star']}/{r['n_operations']} | "
              f"L {r['L_start']:.4f} -> {r['L_min']:.4f} (dip {r['dip']:+.4f}, "
              f"{r['dip_pct_of_start']:+.2f}% of start) | "
              f"{r['randomisation']:.1%} of entities moved | L_end {r['L_end']:.4f}")
        pd.DataFrame([r]).to_csv(out_dir / "ranking_report.csv", index=False)
        pd.DataFrame({"k": search.ks, "leakage": search.leakages}).to_csv(
            out_dir / "leakage_trace.csv", index=False)

    if curve:
        if search is not None and ranking_method == "hybrid":
            # Two phases on one axis: the descent that located the optimum, and
            # the random interpolation that the pct_* folders actually contain.
            k = search.k_star
            plot_leakage_curves(
                [(search.ks[:k + 1], search.leakages[:k + 1]),
                 (search.ks[k:], search.leakages[k:])],
                out_dir / "leakage_vs_k.png",
                labels=[f"descent to the optimum ({hybrid_base})", "random interpolation (emitted)"],
                L_start=search.leakages[0], L_end=search.leakages[-1])
        elif search is not None:
            # The walk already produced the curve exactly; nothing to recompute.
            plot_leakage_curves([(search.ks, search.leakages)], out_dir / "leakage_vs_k.png",
                                labels=[ranking_method],
                                L_start=search.leakages[0], L_end=search.leakages[-1])
        else:
            plot_leakage_curve(interp_label_start, interp_label_end, ranked, interp_names,
                               interp_metric, out_dir / "leakage_vs_k.png", weights=interp_weights)

    fold_names = sorted(set(sweep_start.values()) | set(interp_label_end.values()))

    def to_entity_split(cluster_split):
        """Unpack a cluster-level split to entities, backfilling dropped ones."""
        es = {n: cluster_split[cluster_map[n]] for n in names}
        for did in dropped_ids:
            es[did] = es[restore_map[did]] if did in restore_map else label_start[did]
        return es

    def write_split(entity_split, target_dir):
        """Re-partition the original rows into one file per fold."""
        target_dir.mkdir(parents=True, exist_ok=True)
        rf = all_rows[id_col].map(entity_split)
        for fold in fold_names:
            all_rows[rf == fold].to_csv(target_dir / f"{fold}.csv", index=False)

    results = []
    for pct in percentages:
        if k_method == "leakage":
            result = generate_split(sweep_start, interp_label_end, ranked, interp_names,
                                    interp_metric, percentage=pct, weights=interp_weights)
        elif k_method == "linear":
            result = generate_split_linear(sweep_start, interp_label_end, ranked, interp_names,
                                           interp_metric, percentage=pct, weights=interp_weights)
        else:
            raise ValueError(f"Unknown k_method: {k_method!r}. Use 'leakage' or 'linear'.")

        # Clusters carry their members with them; with no clustering this is the identity.
        entity_split = to_entity_split(result.split)

        pct_dir = out_dir / f"pct_{pct}"
        write_split(entity_split, pct_dir)

        if plots:
            save_t_sne(pct_dir, dataset, entity_split, entity_split, fold_names)

        pw = leakage_pairwise(result.split, interp_names, interp_metric, interp_weights)
        results.append({"percentage_requested": pct, "percentage_achieved": result.percentage_achieved,
                        "leakage": result.leakage_achieved, "k": result.k,
                        "n_operations": result.n_operations,
                        **{f"leakage_{k}": v for k, v in pw.items()}})
        print(f"pct={pct:>3} | k={result.k:>4}/{result.n_operations} | leakage={result.leakage_achieved:.4f} "
              f"| train-test={pw['train-test']:.4f} train-val={pw['train-val']:.4f} val-test={pw['val-test']:.4f}")

    # The minimum of the curve rarely coincides with a requested percentage,
    # so it is written out separately.
    if search is not None:
        opt_cluster = (sweep_start if ranking_method == "hybrid"
                       else apply_k_cycles(interp_label_start, ranked,
                                           interp_label_end, search.k_star))
        write_split(to_entity_split(opt_cluster), out_dir / "optimum")
        pw = leakage_pairwise(opt_cluster, interp_names, interp_metric, interp_weights)
        print(f"  optimum split -> {out_dir / 'optimum'} | k={search.k_star} "
              f"leakage={search.report['L_min']:.4f} "
              f"| train-test={pw['train-test']:.4f} train-val={pw['train-val']:.4f} "
              f"val-test={pw['val-test']:.4f}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "leakage_summary.csv", index=False)
    return results_df


def eulerian_continuous_split_1D(
        start_dir: Path,
        out_dir: Path,
        datatype: str,
        id_col: str,
        value_col: str,
        percentages: List[float],
        similarity: str = "ecfp",
        folds: Optional[List[str]] = None,
        plots: bool = True,
        curve: bool = True,
        weights: Optional[Dict[str, float]] = None,
        num_clusters: Optional[int] = None,
        ranking_method: str = "leakage",
        ranking_seed: Optional[int] = None,
        cache_path: Optional[Path] = None,
        k_method: str = "leakage",
        dataset=None,
        strata: Optional[Dict[str, object]] = None,
        strata_col: Optional[str] = None,
        end_seed: Optional[int] = None,
        require_eulerian: bool = True,
        balanced_budget: bool = True,
        candidates: Optional[int] = None,
        ranking_epsilon: Optional[float] = None,
        hybrid_base: str = "local",
) -> pd.DataFrame:
    """Interpolate away from a split towards a random endpoint of the same shape.

    Same as :func:`continuous_split_1D`, except the end split is constructed
    rather than read. It is a random relabelling of ``start_dir`` that keeps
    each fold's entity count exactly as DataSAIL left it, and, when strata are
    given, each (stratum, fold) count as well.

    Equal fold sizes make the transition graph balanced, so the decomposition
    is pure cycles with no leftovers, and every intermediate split has the same
    fold sizes as the starting one. The size constraint therefore holds along
    the whole sweep rather than only at the two ends, which removes the
    proportion drift that otherwise sits underneath the leakage curve.

    Parameters
    ----------
    start_dir : Path
        The split to interpolate away from, normally the DataSAIL one. Its fold
        sizes are what get preserved.
    out_dir : Path
        Where to write the results. The generated endpoint is saved alongside
        them in ``out_dir/random_end_split`` so the run can be inspected and
        reproduced.
    datatype, id_col, value_col, percentages, similarity, folds, plots, curve,
    weights, num_clusters, ranking_method, ranking_seed, cache_path, k_method,
    dataset, strata, strata_col
        As in :func:`continuous_split_1D`.
    end_seed : int, optional
        Seed for the random endpoint. Pass one to make the whole run
        reproducible.

        The endpoint is balanced over the entities present in the similarity
        dataset. Entities dropped during its construction, typically SMILES
        RDKit cannot parse, keep their starting fold and take no part in the
        interpolation.
    require_eulerian : bool, default True
        Raise if any leftover survives, which should not happen here. Left on
        by default because a leftover means the guarantee has been lost.
    balanced_budget : bool, default True
        Keep the cluster-level graph balanced too, so ``require_eulerian``
        still holds when ``num_clusters`` is set.

    Returns
    -------
    pandas.DataFrame
        As :func:`continuous_split_1D`.

    Notes
    -----
    Fold sizes are preserved in **entities**, not rows. For a molecule dataset
    one entity is one row and the two coincide; for weighted data, entities
    differ in how many rows they carry, so row counts per fold still move.
    """
    folds = folds or ["train", "val", "test"]
    start_dir, out_dir = Path(start_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_rows = load_all_rows(start_dir, folds, require=True)
    points, label_start = load_fold_labels(start_dir, id_col, value_col, folds)

    if strata is None and strata_col is not None:
        strata = (start_rows.drop_duplicates(subset=id_col)
                            .set_index(id_col)[strata_col].to_dict())

    # The endpoint has to be balanced over the entities that actually reach the
    # transition graph, not over every row in the CSVs. Dataset construction
    # drops whatever RDKit cannot parse, and taking even a handful of entities
    # out of a balanced assignment unbalances it again. Build the dataset here
    # and hand it down, so it is still built exactly once.
    if dataset is None:
        dataset = build_similarity_dataset(datatype, points, similarity=similarity,
                                           cache_path=cache_path)
    survivors = set(dataset.cluster_names)
    dropped = set(points) - survivors

    label_end = random_split_like(label_start, seed=end_seed, strata=strata, subset=survivors)

    # Re-partition the ORIGINAL rows rather than writing a two-column stub: the
    # end split has to carry the same columns and the same row set, otherwise
    # the start/end union inside continuous_split_1D grows NaN columns and
    # stops de-duplicating, and the invented rows land in the output CSVs.
    end_dir = out_dir / "random_end_split"
    end_dir.mkdir(parents=True, exist_ok=True)
    row_folds = start_rows[id_col].map(label_end)
    for fold in sorted(set(label_end.values())):
        start_rows[row_folds == fold].to_csv(end_dir / f"{fold}.csv", index=False)

    sizes = {f: sum(1 for n, v in label_start.items() if v == f and n in survivors)
             for f in sorted(set(label_start.values()))}
    print(f"  random end split -> {end_dir}; entity fold sizes {sizes} (identical by construction)"
          + (f"; {len(dropped)} entity/entities absent from the similarity dataset keep "
             f"their start fold" if dropped else ""))

    return continuous_split_1D(
        start_dir=start_dir, end_dir=end_dir, out_dir=out_dir,
        datatype=datatype, id_col=id_col, value_col=value_col,
        percentages=percentages, similarity=similarity, folds=folds,
        plots=plots, curve=curve, weights=weights, num_clusters=num_clusters,
        ranking_method=ranking_method, ranking_seed=ranking_seed,
        cache_path=cache_path, k_method=k_method, dataset=dataset,
        strata=strata, require_eulerian=require_eulerian,
        balanced_budget=balanced_budget,
        candidates=candidates, ranking_epsilon=ranking_epsilon,
        hybrid_base=hybrid_base,
    )
