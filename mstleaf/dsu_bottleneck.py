#!/usr/bin/env python3
"""
Compact O(n)-memory Kruskal Union-by-Rank DSU Bottleneck Tree,
Nagamochi-Ibaraki k-Forest (F_k = T_1 U ... U T_k, default F_2),
and Tarjan O(|V| + |E|) Bridge & Articulation-Point Detector.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Set, Tuple

Edge = Tuple[int, int]


def norm_e(u: int, v: int) -> Edge:
    return (u, v) if u < v else (v, u)


class CompactDSUBottleneck:
    """
    Uncompressed Union-by-Rank Kruskal DSU Tree:
      - O(n) memory (parent, rank, link_w, merge_step)
      - Exact minimax bottleneck B_MST(u, v) in <= log2(n) pointer hops
    """

    def __init__(
        self,
        n: int,
        weighted_edges: Sequence[Tuple[float, int, int]],
        *,
        already_sorted: bool = False,
    ) -> None:
        self.n = n
        self.parent = list(range(n))
        self.rank = [0] * n
        self.link_w = [math.inf] * n
        self.merge_step = [10**9] * n
        self.mst_edges: Set[Edge] = set()

        ordered = weighted_edges if already_sorted else sorted(weighted_edges, key=lambda x: x[0])
        step = 0
        target = n - 1
        for w, u, v in ordered:
            if u == v:
                continue
            ru = self._find_root(u)
            rv = self._find_root(v)
            if ru != rv:
                step += 1
                if self.rank[ru] < self.rank[rv]:
                    ru, rv = rv, ru
                self.parent[rv] = ru
                self.link_w[rv] = w
                self.merge_step[rv] = step
                if self.rank[ru] == self.rank[rv]:
                    self.rank[ru] += 1
                self.mst_edges.add(norm_e(u, v))
                if step == target:
                    break

        root_to_cid: Dict[int, int] = {}
        self.comp = [0] * n
        for i in range(n):
            r = self._find_root(i)
            if r not in root_to_cid:
                root_to_cid[r] = len(root_to_cid)
            self.comp[i] = root_to_cid[r]
        self.num_components = len(root_to_cid)

    def _find_root(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            x = p[x]
        return x

    def bottleneck(self, u: int, v: int) -> float:
        """Exact max edge weight on the MST path between u and v."""
        if u == v:
            return 0.0
        if self.comp[u] != self.comp[v]:
            return math.inf
        res = -math.inf
        p = self.parent
        ms = self.merge_step
        lw = self.link_w
        while u != v:
            if ms[u] < ms[v]:
                if lw[u] > res:
                    res = lw[u]
                u = p[u]
            else:
                if lw[v] > res:
                    res = lw[v]
                v = p[v]
        return res


def nagamochi_ibaraki_fk(
    n: int,
    weighted_edges: Sequence[Tuple[float, int, int]],
    k_trees: int = 2,
) -> Tuple[Set[Edge], Set[Edge], CompactDSUBottleneck]:
    """
    Build weighted Nagamochi-Ibaraki k-forest F_k = T_1 U ... U T_k in a single sort.
      - k_trees = 1: T_1 = MST(G) (1-edge-connected)
      - k_trees = 2: F_2 = T_1 U T_2 (provably preserves 2-edge-connectivity / 0 Tarjan bridges)
      - k_trees = 3: F_3 = T_1 U T_2 U T_3 (3-edge-connectivity certificate)
    Returns (T_1, F_k, dsu_T1).
    """
    sorted_e = sorted(weighted_edges, key=lambda x: x[0])
    dsu1 = CompactDSUBottleneck(n, sorted_e, already_sorted=True)
    t1 = set(dsu1.mst_edges)
    fk: Set[Edge] = set(t1)
    rem = [item for item in sorted_e if norm_e(item[1], item[2]) not in fk]
    for _ in range(1, max(1, k_trees)):
        if not rem:
            break
        dsu_i = CompactDSUBottleneck(n, rem, already_sorted=True)
        fk |= dsu_i.mst_edges
        rem = [item for item in rem if norm_e(item[1], item[2]) not in fk]
    return t1, fk, dsu1


def nagamochi_ibaraki_f2(
    n: int,
    weighted_edges: Sequence[Tuple[float, int, int]],
) -> Tuple[Set[Edge], Set[Edge], CompactDSUBottleneck]:
    """Convenience wrapper for F_2 = T_1 U T_2 (2-edge-connectivity certificate)."""
    return nagamochi_ibaraki_fk(n, weighted_edges, k_trees=2)


def tarjan_connectivity(n: int, edges: Sequence[Edge]) -> Tuple[int, List[Edge], List[int]]:
    """
    Tarjan's O(|V| + |E|) iterative connected-component, bridge (2-edge-connectivity),
    and articulation-point (2-vertex-connectivity) detector.

    Returns (num_components, bridges, articulation_points).
      - 2-edge-connected iff num_components == 1 and len(bridges) == 0.
      - 2-vertex-connected (biconnected, n >= 3) iff num_components == 1 and len(articulation_points) == 0.
    """
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].append(v)
            adj[v].append(u)

    disc = [-1] * n
    low = [0] * n
    children = [0] * n
    is_art = [False] * n
    timer = 0
    comps = 0
    bridge_list: List[Edge] = []

    for start in range(n):
        if disc[start] != -1:
            continue
        comps += 1
        disc[start] = low[start] = timer
        timer += 1
        stack = [(start, -1, 0)]
        while stack:
            u, par, idx = stack[-1]
            if idx < len(adj[u]):
                stack[-1] = (u, par, idx + 1)
                v = adj[u][idx]
                if v == par:
                    continue
                if disc[v] == -1:
                    children[u] += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, u, 0))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if par != -1:
                    if low[u] < low[par]:
                        low[par] = low[u]
                    if low[u] > disc[par]:
                        bridge_list.append(norm_e(u, par))
                    if low[u] >= disc[par]:
                        is_art[par] = True
        is_art[start] = children[start] >= 2

    art_points = [i for i, flag in enumerate(is_art) if flag]
    return comps, bridge_list, art_points


def find_tarjan_bridges(n: int, edges: Sequence[Edge]) -> Tuple[int, List[Edge]]:
    """Tarjan's O(|V| + |E|) iterative bridge & connected-component detector."""
    comps, bridge_list, _ = tarjan_connectivity(n, edges)
    return comps, bridge_list


def count_tarjan_bridges(n: int, edges: Sequence[Edge]) -> Tuple[int, int]:
    """Returns (num_components, num_bridges). A graph is 2-edge-connected iff (1, 0)."""
    comps, blist, _ = tarjan_connectivity(n, edges)
    return comps, len(blist)


def find_articulation_points(n: int, edges: Sequence[Edge]) -> Tuple[int, List[int]]:
    """Tarjan's O(|V| + |E|) iterative articulation-point (cut-vertex) detector."""
    comps, _, art_points = tarjan_connectivity(n, edges)
    return comps, art_points


def count_articulation_points(n: int, edges: Sequence[Edge]) -> Tuple[int, int]:
    """Returns (num_components, num_articulation_points). Biconnected (n >= 3) iff (1, 0)."""
    comps, _, art_points = tarjan_connectivity(n, edges)
    return comps, len(art_points)
