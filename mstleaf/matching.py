#!/usr/bin/env python3
"""
2Match: Christofides-Lite Greedy + 2-Opt Odd-Vertex Matching in O(|E| log |E|).

Pairs odd-degree vertices of a spanning tree T (typically T_1 = MST(G),
T_2, or a rotated MST T_1(pi)) using edges present in `edge_map` with 1-to-1
capacity, then refines pairs via 2-opt matching swaps to eliminate crossed
pairings and Cross-Cluster Core Shadowing.

Note on sparse inputs:
  Because this operator only inspects edges present in `edge_map` (preserving
  O(|E| log n) scaling without O(n^2) pair enumeration), on very sparse edge maps
  it returns a maximal 2-opt-refined matching within `edge_map` (some odd vertices
  may remain unmatched if no edge in `edge_map` connects them to another free odd
  vertex).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from mstleaf.dsu_bottleneck import Edge, norm_e


def odd_vertex_2opt_matching(
    n: int,
    tree_edges: Sequence[Edge],
    edge_map: Dict[Edge, float],
    *,
    potentials: Optional[Sequence[float]] = None,
    max_passes: int = 20,
) -> Dict[Edge, float]:
    """
    Build a greedy + 2-opt matching over the odd-degree vertices of `tree_edges`
    using only edges present in `edge_map` (O(|E| log |E|) time and O(|E|) memory).

    If `potentials` (`pi[0..n-1]`) is provided, pairs are ranked and 2-opt swapped
    under rotated weights `w(u, v) + pi[u] + pi[v]`, while the returned dict maps
    each matched edge to its true unrotated weight `edge_map[e]`.
    """
    deg = [0] * n
    for u, v in tree_edges:
        if u != v:
            deg[u] += 1
            deg[v] += 1

    odd_set: Set[int] = {u for u in range(n) if deg[u] % 2 == 1}
    if len(odd_set) < 2:
        return {}

    def cost(a: int, b: int) -> float:
        w = edge_map.get(norm_e(a, b))
        if w is None:
            return math.inf
        if potentials is not None:
            return w + potentials[a] + potentials[b]
        return w

    # 1. Enumerate only edges present in `edge_map` between odd-degree vertices: O(|E|)
    cand_edges: List[Tuple[float, int, int]] = []
    odd_adj: Dict[int, List[int]] = {u: [] for u in odd_set}
    for (u, v), w in edge_map.items():
        if u != v and u in odd_set and v in odd_set:
            c = (w + potentials[u] + potentials[v]) if potentials is not None else w
            if math.isfinite(c):
                cand_edges.append((c, u, v))
                odd_adj[u].append(v)
                odd_adj[v].append(u)

    cand_edges.sort(key=lambda x: x[0])

    # Greedy maximal matching in O(|E|)
    partner: Dict[int, int] = {}
    pairs: List[List[int]] = []
    pair_idx: Dict[int, int] = {}
    for _, u, v in cand_edges:
        if u not in partner and v not in partner:
            pid = len(pairs)
            partner[u] = v
            partner[v] = u
            pair_idx[u] = pid
            pair_idx[v] = pid
            pairs.append([u, v])

    # 2. Sparse O(|E|)-per-pass 2-opt matching refinement (only checks existing edge_map neighbors)
    for _ in range(max_passes):
        improved = False
        for i in range(len(pairs)):
            a, b = pairs[i]
            cur_ab = cost(a, b)
            for c in odd_adj[a]:
                j = pair_idx.get(c, -1)
                if j <= i:
                    continue
                p0, p1 = pairs[j]
                d = p1 if p0 == c else p0
                cur2 = cur_ab + cost(c, d)
                s1 = cost(a, c) + cost(b, d)
                if s1 < cur2 - 1e-9:
                    pairs[i] = [a, c]
                    pairs[j] = [b, d]
                    partner[a] = c; partner[c] = a
                    partner[b] = d; partner[d] = b
                    pair_idx[c] = i; pair_idx[b] = j
                    improved = True
                    break
        if not improved:
            break

    out: Dict[Edge, float] = {}
    for a, b in pairs:
        e = norm_e(a, b)
        if e in edge_map:
            out[e] = edge_map[e]
    return out
