"""The fold-transition graph, its decomposition, and the endpoints that shape it.

Two splits of the same entities define a directed multigraph: the nodes are the
folds, and each entity that changes fold contributes one edge from where it
starts to where it ends. Walking from one split to the other means consuming
every edge exactly once.

Applying edges one at a time would break the split, because an entity leaving
``train`` has to be replaced by another arriving there if the fold sizes are to
hold. Decomposing the graph into *cycles* solves that: rotating the entities
around a closed walk moves every entity and leaves every fold the same size.
Whatever cannot be closed into a cycle is returned separately as *leftovers*,
and those do change fold sizes.

Two constructions in this module control what the decomposition can produce.
:func:`random_split_like` builds an endpoint that leaves the graph balanced, so
there are no leftovers at all; :func:`decompose_by_stratum` colours the edges by
class so that every cycle moves entities within a single stratum.
"""
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

#: One interpolation step: a tuple of entity names. Length > 1 is a cycle, to be
#: rotated; length 1 is a leftover, to be sent straight to its end fold.
Operation = Tuple[str, ...]


def build_split_graph(
        start_split: Dict[str, str],
        end_split: Dict[str, str],
        names: List[str],
):
    """Build the directed multigraph of fold changes between two splits.

    Parameters
    ----------
    start_split : dict
        Entity name -> fold, at the start of the interpolation.
    end_split : dict
        Entity name -> fold, at the end.
    names : list of str
        Entities to consider. Both splits must label all of them.

    Returns
    -------
    networkx.MultiDiGraph
        Nodes are fold names. Every entity whose fold differs between the two
        splits adds one edge ``start -> end`` carrying the entity name in its
        ``name`` attribute. Entities that keep their fold add no edge, so they
        are never moved.
    """
    graph = nx.MultiDiGraph()
    graph.add_nodes_from({start_split[name] for name in names} | {end_split[name] for name in names})
    for name in names:
        u, v = start_split[name], end_split[name]
        if u != v:
            graph.add_edge(u, v, name=name)
    return graph


def decompose(graph: nx.MultiDiGraph):
    """Split the transition graph into cycles plus leftovers.

    The walk follows Hierholzer's algorithm for Eulerian circuits. Starting
    from a node, it consumes unused edges one by one and pushes the nodes it
    visits onto a stack. Revisiting a node on the stack closes a loop, which is
    popped off as a cycle; the walk then continues from where the loop closed.
    When a walk runs out of edges without closing, the entities collected so far
    cannot be rotated and become leftovers.

    A graph where every fold keeps its size has equal in- and out-degree at each
    node, so the walk can only ever stall at the node it began from, and that
    node closes a cycle instead of stalling. Such a graph therefore yields no
    leftovers at all. Unequal fold sizes between the endpoints are what produce
    them.

    The walk is deterministic for a given graph, but it is only one of many
    valid decompositions.

    Parameters
    ----------
    graph : networkx.MultiDiGraph
        Output of :func:`build_split_graph`.

    Returns
    -------
    (list of Operation, list of str)
        The cycles, each a tuple of entity names in rotation order, and the
        leftover entity names.
    """
    # A plain adjacency list is faster to consume than the networkx view, and
    # popping from it is how edges get marked as used.
    adj: Dict[str, List[Tuple[str, str]]] = {n: [] for n in graph.nodes()}
    for u, v, data in graph.edges(data=True):
        adj[u].append((v, data["name"]))

    cycles: List[Tuple[str, ...]] = []
    leftover: List[str] = []

    for start in list(graph.nodes()):
        while adj[start]:
            stack_nodes = [start]
            stack_names: List[str] = []
            pos = {start: 0}   # node -> its index in stack_nodes

            while True:
                node = stack_nodes[-1]
                if not adj[node]:
                    # Dead end: nothing here can be closed into a cycle.
                    leftover.extend(stack_names)
                    break
                nxt, name = adj[node].pop()
                stack_names.append(name)

                if nxt in pos:
                    # Closed a loop. Cut it off the stack and keep walking.
                    idx = pos[nxt]
                    cycles.append(tuple(stack_names[idx:]))
                    del stack_names[idx:]
                    for removed in stack_nodes[idx + 1:]:
                        del pos[removed]
                    del stack_nodes[idx + 1:]
                else:
                    stack_nodes.append(nxt)
                    pos[nxt] = len(stack_nodes) - 1

    return cycles, leftover


def random_split_like(
        label_start: Dict[str, str],
        seed: Optional[int] = None,
        strata: Optional[Dict[str, object]] = None,
        subset: Optional[set] = None,
) -> Dict[str, str]:
    """Build a random endpoint that leaves the transition graph balanced.

    The fold labels of ``label_start`` are kept as a multiset and reassigned to
    shuffled entities, so every fold ends with exactly the number of entities it
    started with. Equal fold sizes mean equal in- and out-degree at every node
    of the graph, so :func:`decompose` returns pure cycles and no leftovers, and
    every intermediate split along the sweep has the same fold sizes as the
    starting split. The size constraint DataSAIL was given therefore holds all
    the way along, not only at the two ends.

    With ``strata``, the shuffle happens inside each stratum, so the count is
    preserved per (stratum, fold) cell and every stratum subgraph is balanced on
    its own. That is what :func:`decompose_by_stratum` needs to return no
    leftovers either.

    Parameters
    ----------
    label_start : dict
        Entity name -> fold, the split whose shape is to be preserved.
    seed : int, optional
        Seed for the shuffle. Pass one to make the endpoint reproducible.
    strata : dict, optional
        Entity name -> class. When given, shuffling is confined to each class.
    subset : set, optional
        Restrict the shuffle to these entities; everything else keeps its start
        fold. Pass the entities that will actually reach the transition graph.
        Dataset construction silently drops whatever RDKit cannot parse, and
        removing even a handful of entities from a balanced assignment
        unbalances it again, which is what reintroduces leftovers.

    Returns
    -------
    dict
        Entity name -> fold, a random relabelling with identical per-fold (and
        per-stratum-per-fold) counts over ``subset``.
    """
    rng = np.random.default_rng(seed)
    out: Dict[str, str] = dict(label_start)   # anything outside `subset` keeps its start fold
    groups: Dict[object, List[str]] = {}
    for name in label_start:
        if subset is not None and name not in subset:
            continue
        groups.setdefault(None if strata is None else strata[name], []).append(name)

    for members in groups.values():
        labels = [label_start[m] for m in members]   # the multiset of folds is untouched
        order = rng.permutation(len(members))        # only the carrier names move
        for pos, i in enumerate(order):
            out[members[i]] = labels[pos]
    return out


def decompose_by_stratum(
        label_start: Dict[str, str],
        label_end: Dict[str, str],
        names: List[str],
        strata: Dict[str, object],
):
    """Decompose the transition graph one stratum at a time.

    Every edge inherits the stratum of the entity that carries it, and each
    colour class is decomposed on its own, so every cycle is monochromatic by
    construction. Rotating a monochromatic cycle moves entities only inside
    their own stratum: each fold on the cycle gives up one member of that
    stratum and receives one, and no other stratum is touched. The whole
    (stratum x fold) contingency table is therefore invariant at every step,
    which is the stratification constraint DataSAIL enforces at its endpoints.

    Nothing here is limited to two strata; the rule is per colour. More strata
    simply means smaller subgraphs, hence fewer cycles and more leftovers,
    unless the endpoint is balanced per stratum as
    :func:`random_split_like` makes it.

    Parameters
    ----------
    label_start, label_end : dict
        Entity name -> fold at each endpoint.
    names : list of str
        Entities to consider.
    strata : dict
        Entity name -> class. Any hashable value works as a class label.

    Returns
    -------
    dict
        Class -> ``(cycles, leftover)``, in the shape the ranking functions
        expect.
    """
    members_of: Dict[object, List[str]] = {}
    for n in names:
        members_of.setdefault(strata[n], []).append(n)
    return {s: decompose(build_split_graph(label_start, label_end, members))
            for s, members in members_of.items()}


def strata_profile(split: Dict[str, str], strata: Dict[str, object]) -> pd.DataFrame:
    """Cross-tabulate a split by stratum and fold.

    The check that monochromatic cycles actually did their job: run it on the
    split written at 0% and again at 100%, and the two tables should be
    identical cell for cell.

    Parameters
    ----------
    split : dict
        Entity name -> fold.
    strata : dict
        Entity name -> class.

    Returns
    -------
    pandas.DataFrame
        Rows are strata, columns are folds, values are entity counts. Entities
        missing from either mapping are dropped.
    """
    df = pd.DataFrame({"fold": pd.Series(split), "stratum": pd.Series(strata)}).dropna()
    return pd.crosstab(df["stratum"], df["fold"])
