"""Plotting the leakage curve.

Figures are built straight from ``matplotlib.figure.Figure`` instead of through
pyplot. That matters for two reasons. A library must not call
``matplotlib.use()``: it overrides whatever backend the caller chose, which
silently kills inline plotting for the rest of their notebook session. And
pyplot keeps a global "current figure" that DataSAIL's own ``save_matrix_tsne``
draws onto, so a figure left open here would end up underneath the next t-SNE
plot. A bare Figure is registered nowhere, needs no closing, and picks its
writer from the file extension, so it works headless with no backend set.
"""
from matplotlib.figure import Figure

from .apply import apply_cycle
from .leakage import leakage


def plot_leakage_curve(start_split, end_split, ranked_operations, names, metric, out_path, weights=None, max_points=300):
    """Plot leakage against the number of applied operations.

    Walks the whole ranked list, applying every operation in order, and records
    leakage at evenly spaced points along the way. The two endpoint leakages
    are drawn as horizontal reference lines.

    The shape of this curve is the main diagnostic for a run. Under leakage
    ranking it typically dips before rising, because the cheapest operations
    reduce leakage below the starting split; under random ranking it is closer
    to a straight line.

    Parameters
    ----------
    start_split, end_split : dict
        Entity name -> fold at each endpoint.
    ranked_operations : list of (Operation, float)
        Output of a ranking function.
    names : list of str
        Entities, in the same order as the rows of ``metric``.
    metric : numpy.ndarray
        Square similarity matrix.
    out_path : str or Path
        Where to write the PNG.
    weights : dict, optional
        Entity name -> weight.
    max_points : int, default 300
        How many points to evaluate along the curve. Only the resolution of the
        picture depends on this; every operation is applied regardless, so the
        split the walk ends on is unaffected.

    Returns
    -------
    (list of int, list of float)
        The sampled k values and their leakages, so the curve can be measured
        rather than only looked at. ``min(leakages) - leakages[0]`` is the depth
        of the dip below the starting split.
    """
    # leakage() rebuilds a full n x n matrix every call. With thousands of
    # operations that dominates runtime for BOTH ranking methods. Sample at
    # most max_points of them -- apply_cycle still runs for every operation,
    # so the final split is unaffected, only curve resolution changes.
    n_ops = len(ranked_operations)
    stride = max(1, n_ops // max_points)

    split = dict(start_split)
    ks = [0]
    leakages = [leakage(split, names, metric, weights)]
    for i, (operation, _) in enumerate(ranked_operations, start=1):
        split = apply_cycle(split, operation, end_split)
        if i % stride == 0 or i == n_ops:
            ks.append(i)
            leakages.append(leakage(split, names, metric, weights))
    L_start = leakage(start_split, names, metric, weights)
    L_end = leakage(end_split, names, metric, weights)

    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    ax.plot(ks, leakages, "-", lw=1.5)
    ax.axhline(L_start, color="#e34948", lw=1.5, ls="--", label="L(start_split)")
    ax.axhline(L_end, color="#1baf7a", lw=1.5, ls="--", label="L(end_split)")
    ax.set_xlabel("k (number of ranked operations applied)")
    ax.set_ylabel("Leakage")
    ax.set_title("Leakage vs. number of applied cycle operations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    return ks, leakages


def plot_leakage_curves(traces, out_path, labels=None, L_start=None, L_end=None,
                        step=0.05, title="Leakage vs. number of applied cycle operations"):
    """Draw several leakage curves on one axis.

    Takes traces that have already been computed rather than walking the
    operations itself. The local-search rankers produce their curve as a
    by-product, so no leakage has to be re-evaluated for the plot.

    Parameters
    ----------
    traces : sequence of (ks, leakages)
        One pair per series. ``ks`` is the number of operations applied.
    out_path : str or Path
        Where to write the PNG.
    labels : sequence of str, optional
        Legend entries, one per trace.
    L_start, L_end : float, optional
        Endpoint leakages, drawn as dashed reference lines.
    step : float, default 0.05
        Fraction of the sweep between drawn points, so 0.05 marks every 5%. Only
        the drawing is thinned; the traces themselves are untouched.
    title : str
        Plot title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for i, (ks, leakages) in enumerate(traces):
        ks, leakages = list(ks), list(leakages)
        stride = max(1, int(len(ks) * step)) if step else 1
        keep = sorted(set(list(range(0, len(ks), stride)) + [len(ks) - 1]))
        lbl = labels[i] if labels is not None and i < len(labels) else f"run {i + 1}"
        ax.plot([ks[j] for j in keep], [leakages[j] for j in keep],
                marker=markers[i % len(markers)], ms=4, lw=1.4, label=lbl)
    if L_start is not None:
        ax.axhline(L_start, color="#e34948", lw=1.5, ls="--", label="L(start_split)")
    if L_end is not None:
        ax.axhline(L_end, color="#1baf7a", lw=1.5, ls="--", label="L(end_split)")
    ax.set_xlabel("k (number of ranked operations applied)")
    ax.set_ylabel("Leakage")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    return fig
