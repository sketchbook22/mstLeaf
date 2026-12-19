#!/usr/bin/env python3
"""
mstLeaf Core Operators (Metric-Agnostic, O(|E| log n)):
  Tier 1 (Single-Pass, Zero-Ascent):
    1. `mst_leaf_prune`: Prune non-F_k interior-to-interior edges exceeding a
       threshold (multiplicative ratio d / B_MST or additive 0-ascent alpha-nearness
       d - B_MST) while preserving F_k connectivity (0 Tarjan bridges for k >= 2)
       and protecting MST leaves.
    2. `mst_leaf_graft`: Constructive inverse — graft `g` high-value non-MST chords
       per MST leaf onto F_2, Plain k-NN, or any base candidate graph.
  Tier 2 (Iterative Lightweight-Rotation + 2Match):
    3. `mst_leaf_alternator` / `mst_leaf_auto`: 2-3 cycle discrete degree-potential
       rotation with RPAPG grafting, pool-level full_F2 floor, and O(|E| log |E|) 2Match.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from mstleaf._c_backend import c_mst_leaf_prune, has_c_backend
from mstleaf.dsu_bottleneck import (
    CompactDSUBottleneck,
    Edge,
    nagamochi_ibaraki_fk,
    norm_e,
)
from mstleaf.f2 import build_fk_floor
from mstleaf.matching import odd_vertex_2opt_matching


def dist_euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def build_exact_pool(
    points: Sequence[Sequence[float]],
    pool_k: int = 64,
) -> List[List[Tuple[float, int]]]:
    """Build exact per-vertex sorted (dist, nbr) neighbor lists."""
    n = len(points)
    pk = min(max(0, n - 1), pool_k)
    pool: List[List[Tuple[float, int]]] = []
    for i in range(n):
        pi = points[i]
        row = sorted((dist_euclidean(pi, points[j]), j) for j in range(n) if j != i)[:pk]
        pool.append(row)
    return pool


def compute_mst_degrees(n: int, mst_edges: Sequence[Edge]) -> List[int]:
    """Compute per-vertex degree in T_1 = MST(G) in O(n) time."""
    deg = [0] * n
    for u, v in mst_edges:
        deg[u] += 1
        deg[v] += 1
    return deg


def mst_leaf_prune(
    n: int,
    edge_map: Dict[Edge, float],
    ratio_threshold: float = 1.20,
    fk_trees: int = 2,
    protect_leaves: bool = True,
    *,
    score_mode: str = "ratio",
    backend: str = "python",
) -> Dict[str, object]:
    """
    Prune non-F_k edges between interior MST vertices exceeding `ratio_threshold`.

    Parameters:
      - `score_mode`:
          * `"ratio"` (default): prune if `d(u, v) / max(B_MST(u, v), 1e-12) >= ratio_threshold`
          * `"additive"`: prune if `d(u, v) - B_MST(u, v) >= ratio_threshold` (0-ascent alpha-nearness)
      - `fk_trees`: When `>= 2`, Nagamochi-Ibaraki F_k guarantees zero new Tarjan bridges
        or graph splits (note: 2-edge-connectivity, not 2-vertex-connectivity).
      - `protect_leaves`: When True, edges incident to MST leaves (`mst_deg == 1`) are never pruned.
      - `backend`: `"python"` (default), `"c"` (requires compiled `csrc/libmstleaf.so`), or `"auto"`.
    """
    if score_mode not in ("ratio", "additive"):
        raise ValueError(f"Unknown score_mode: {score_mode!r} (expected 'ratio' or 'additive')")
    if backend not in ("python", "c", "auto"):
        raise ValueError(f"Unknown backend: {backend!r} (expected 'python', 'c', or 'auto')")

    if backend == "c" or (backend == "auto" and has_c_backend()):
        return c_mst_leaf_prune(
            n,
            edge_map,
            ratio_threshold=ratio_threshold,
            fk_trees=fk_trees,
            protect_leaves=protect_leaves,
            score_mode=score_mode,
        )

    weighted = [(w, u, v) for (u, v), w in edge_map.items() if u != v]
    t1, fk, dsu1 = nagamochi_ibaraki_fk(n, weighted, k_trees=max(1, fk_trees))
    prot: Set[Edge] = set() if fk_trees <= 0 else fk
    t1_deg = compute_mst_degrees(n, list(t1))

    kept: Dict[Edge, float] = {}
    pruned: Set[Edge] = set()
    for e, w in edge_map.items():
        if e[0] == e[1]:
            pruned.add(e)
            continue
        if e in prot:
            kept[e] = w
            continue
        if protect_leaves and (t1_deg[e[0]] == 1 or t1_deg[e[1]] == 1):
            kept[e] = w
            continue
        bn = dsu1.bottleneck(e[0], e[1])
        if score_mode == "ratio":
            drop = w / max(bn, 1e-12) >= ratio_threshold
        else:
            drop = (w - bn) >= ratio_threshold
        if drop:
            pruned.add(e)
        else:
            kept[e] = w

    return {
        "edges": set(kept.keys()),
        "edge_map": kept,
        "pruned_edges": pruned,
        "t1_edges": t1,
        "fk_edges": fk,
        "mst_degrees": t1_deg,
    }


def mst_leaf_graft(
    n: int,
    pool: Sequence[Sequence[Tuple[float, int]]],
    base_edges: Optional[Set[Edge]] = None,
    g: int = 2,
    strategy: str = "best_csls",
    fk_trees: int = 2,
    csls_weight: float = 0.6,
    csls_m: int = 8,
    *,
    exclude_base: bool = True,
    mst_source: str = "pool",
) -> Dict[str, object]:
    """
    Constructive inverse of `mst_leaf_prune`:
    For every MST leaf u (`mst_deg[u] == 1`), graft its top `g` non-MST candidate edges
    from `pool[u]` onto `base_edges` (default: F_2 skeleton).

    Each `pool[u]` is automatically sorted ascending by distance (self-loops ignored),
    so callers do not need to pre-sort `pool[u]`.

    Parameters:
      - `exclude_base`: If True (default), candidates already present in `base_edges` are
        excluded before taking top-`g`, so `g` means "`g` *new* chords per leaf".
        If False, only `T_1` edges are excluded (union semantics).
      - `mst_source`: `"pool"` (default) builds T_1/F_k on the full `pool`; `"base"` builds
        T_1/F_k strictly on `base_edges` (preventing pool-level MST leakage when `base_edges`
        is provided).

    Supported strategies:
      - `"best_csls"`: d(u, v) - csls_weight * (r_m(u) + r_m(v))
      - `"min_ratio"`: d(u, v) / B_MST(u, v)
      - `"min_alpha"`: d(u, v) - B_MST(u, v)  (0-ascent additive alpha-nearness)
      - `"nearest_leaf"`: closest other MST leaves (`mst_deg[v] == 1`)
      - `"nearest_non_mst"`: closest non-MST neighbors
    """
    if mst_source not in ("pool", "base"):
        raise ValueError(f"Unknown mst_source: {mst_source!r} (expected 'pool' or 'base')")

    sorted_pool: List[List[Tuple[float, int]]] = []
    emap: Dict[Edge, float] = {}
    r_mean = [0.0] * n
    for u in range(n):
        row = sorted((d, v) for d, v in pool[u] if v != u)
        sorted_pool.append(row)
        ms = min(csls_m, len(row))
        r_mean[u] = sum(d for d, _ in row[:ms]) / max(1, ms)
        for d, v in row:
            e = norm_e(u, v)
            if e not in emap or d < emap[e]:
                emap[e] = d

    if mst_source == "base" and base_edges is not None:
        base_weighted = [
            (emap[norm_e(u, v)], norm_e(u, v)[0], norm_e(u, v)[1])
            for u, v in base_edges
            if u != v and norm_e(u, v) in emap
        ]
        t1, fk, dsu1 = nagamochi_ibaraki_fk(n, base_weighted, k_trees=max(1, fk_trees))
    else:
        weighted = [(w, u, v) for (u, v), w in emap.items()]
        t1, fk, dsu1 = nagamochi_ibaraki_fk(n, weighted, k_trees=max(1, fk_trees))

    t1_deg = compute_mst_degrees(n, list(t1))

    base: Set[Edge] = set(fk) if base_edges is None else set(base_edges)
    excluded: Set[Edge] = (base | t1) if exclude_base else t1
    grafted: Set[Edge] = set()

    for u in range(n):
        if t1_deg[u] != 1:
            continue
        cands = [(d, v) for d, v in sorted_pool[u] if norm_e(u, v) not in excluded]
        if strategy == "nearest_leaf":
            cands = [(d, v) for d, v in cands if t1_deg[v] == 1]
        elif strategy == "best_csls":
            cands.sort(key=lambda dv: dv[0] - csls_weight * (r_mean[u] + r_mean[dv[1]]))
        elif strategy == "min_ratio":
            cands.sort(key=lambda dv: dv[0] / max(dsu1.bottleneck(u, dv[1]), 1e-12))
        elif strategy == "min_alpha":
            cands.sort(key=lambda dv: dv[0] - dsu1.bottleneck(u, dv[1]))
        elif strategy == "nearest_non_mst":
            pass  # sorted_pool[u] is sorted ascending by distance
        else:
            raise ValueError(f"Unknown mst_leaf_graft strategy: {strategy!r}")

        for _, v in cands[:g]:
            grafted.add(norm_e(u, v))

    new_edges = grafted - base
    merged = base | grafted
    return {
        "edges": merged,
        "base_edges": base,
        "grafted_edges": grafted,
        "new_edges": new_edges,
        "t1_edges": t1,
        "fk_edges": fk,
        "mst_degrees": t1_deg,
    }


def mst_leaf_alternator(
    n: int,
    pool: Sequence[Sequence[Tuple[float, int]]],
    base_edges: Optional[Set[Edge]] = None,
    *,
    cycles: int = 3,
    start_with: str = "prune",
    end_with: str = "prune",
    ratio_threshold: float = 1.16,
    g: int = 1,
    graft_strategy: str = "rpapg",
    fk_trees: int = 2,
    f2_floor_source: str = "pool",
    protect_base: bool = False,
    use_2match: bool = True,
    rotated_2match: bool = False,
    t2_2match: bool = False,
    step_penalty: float = 0.15,
    penalty_decay: float = 0.85,
    csls_weight: float = 0.6,
    csls_m: int = 8,
) -> Dict[str, object]:
    """
    Iterative rotate-and-alternate MST-leaf pruning & grafting.

    Composable upgrades (all toggleable for clean ablations):
      - `graft_strategy="rpapg"` (default): Rotated-Potential alpha_pi grafting
        `(d(u, v) + pi[u] + pi[v]) - B_{T_1(pi)}(u, v)`. Also supports `"min_ratio"`,
        `"best_csls"`, `"min_alpha"`, and `"nearest_non_mst"`.
      - `f2_floor_source="pool"` (default): Unions pool-level `full_F2` into `fk_floor`
        so disconnected base graphs (e.g. clustered 10-NN) never lose F_2 bridges.
        Pass `"base"` for legacy base-only F_2 behavior.
      - `use_2match=True` (default): Injects Christofides-lite 2-opt odd-vertex matching
        (`mstleaf.matching.odd_vertex_2opt_matching`) on T_1 and protects matched edges
        in `fk_floor`.
      - `rotated_2match=False`: Optionally runs an additional 2Match pass on the rotated
        MST T_1(pi) after cycle 0 (targets even-degree core endpoints).
      - `t2_2match=False`: Optionally runs an additional 2Match pass on T_2 = F_2 \\ T_1.
    """
    if start_with not in ("prune", "graft"):
        raise ValueError(f"Unknown start_with: {start_with!r} (expected 'prune' or 'graft')")
    if end_with not in ("prune", "graft", "none"):
        raise ValueError(f"Unknown end_with: {end_with!r} (expected 'prune', 'graft', or 'none')")
    if graft_strategy not in ("rpapg", "min_ratio", "best_csls", "min_alpha", "nearest_non_mst"):
        raise ValueError(f"Unknown graft_strategy: {graft_strategy!r}")

    sorted_pool: List[List[Tuple[float, int]]] = []
    full_emap: Dict[Edge, float] = {}
    r_mean = [0.0] * n
    for u in range(n):
        row = sorted((d, v) for d, v in pool[u] if v != u)
        sorted_pool.append(row)
        ms = min(csls_m, len(row))
        r_mean[u] = sum(d for d, _ in row[:ms]) / max(1, ms)
        for d, v in row:
            e = norm_e(u, v)
            if e not in full_emap or d < full_emap[e]:
                full_emap[e] = d

    t1_full, fk_full, fk_floor, em, dsu = build_fk_floor(
        n, full_emap, base_edges=base_edges, fk_trees=fk_trees, floor_source=f2_floor_source
    )
    dsu_unrot = dsu
    init_base = set(em.keys())
    if protect_base:
        fk_floor = fk_floor | init_base
    mw = sum(full_emap[e] for e in t1_full) / max(1, len(t1_full))

    if use_2match:
        match_t1 = odd_vertex_2opt_matching(n, list(t1_full), full_emap)
        for e, d in match_t1.items():
            em[e] = d
            fk_floor.add(e)

    if t2_2match:
        t2_full = fk_full - t1_full
        if t2_full:
            match_t2 = odd_vertex_2opt_matching(n, list(t2_full), full_emap)
            for e, d in match_t2.items():
                em[e] = d
                fk_floor.add(e)

    deg = compute_mst_degrees(n, list(dsu.mst_edges))
    prot_leaves = [deg[u] == 1 for u in range(n)]
    pi = [0.0] * n

    ops: List[str] = []
    for _ in range(max(0, cycles)):
        if start_with == "prune":
            ops.extend(["prune", "rotate", "graft", "rotate"])
        else:
            ops.extend(["graft", "rotate", "prune", "rotate"])
    if end_with in ("prune", "graft"):
        ops.append(end_with)

    cur_pen = step_penalty
    rot_count = 0
    # Additive rotated alpha_pi pruning threshold: (w_r - bn) < (ratio_threshold - 1.0) * mw.
    # Shift-invariant and safe even when negative leaf potentials make w_r or bn <= 0.
    alpha_prune_thr = max(0.0, ratio_threshold - 1.0) * mw
    for op in ops:
        if op == "prune":
            prot = fk_floor | dsu.mst_edges
            kept: Dict[Edge, float] = {}
            for e, w in em.items():
                if e in prot:
                    kept[e] = w
                    continue
                if prot_leaves[e[0]] or prot_leaves[e[1]]:
                    kept[e] = w
                    continue
                w_r = w + pi[e[0]] + pi[e[1]]
                bn = dsu.bottleneck(e[0], e[1])
                if (w_r - bn) < alpha_prune_thr:
                    kept[e] = w
            em = kept
        elif op == "graft":
            for u in range(n):
                if deg[u] != 1:
                    continue
                cands = [(d, v) for d, v in sorted_pool[u] if norm_e(u, v) not in em]
                if graft_strategy == "rpapg":
                    cands.sort(key=lambda dv: (dv[0] + pi[u] + pi[dv[1]]) - dsu.bottleneck(u, dv[1]))
                elif graft_strategy == "min_ratio":
                    cands.sort(key=lambda dv: dv[0] / max(dsu_unrot.bottleneck(u, dv[1]), 1e-12))
                elif graft_strategy == "best_csls":
                    cands.sort(key=lambda dv: dv[0] - csls_weight * (r_mean[u] + r_mean[dv[1]]))
                elif graft_strategy == "min_alpha":
                    cands.sort(key=lambda dv: dv[0] - dsu_unrot.bottleneck(u, dv[1]))
                for d, v in cands[:g]:
                    em[norm_e(u, v)] = d
        elif op == "rotate":
            for u in range(n):
                pi[u] += cur_pen * mw * (deg[u] - 2)
            cur_pen *= penalty_decay
            rot_w = [(w + pi[u] + pi[v], u, v) for (u, v), w in em.items()]
            dsu = CompactDSUBottleneck(n, rot_w)
            deg = compute_mst_degrees(n, list(dsu.mst_edges))
            prot_leaves = [deg[u] == 1 for u in range(n)]
            if rotated_2match and rot_count == 0:
                match_rot = odd_vertex_2opt_matching(n, list(dsu.mst_edges), full_emap, potentials=pi)
                for e, d in match_rot.items():
                    em[e] = d
                    fk_floor.add(e)
            rot_count += 1

    return {
        "edges": set(em.keys()),
        "edge_map": em,
        "base_edges": init_base,
        "fk_edges": fk_floor,
        "mst_degrees": deg,
        "potentials": pi,
        "start_with": start_with,
        "end_with": end_with,
        "cycles": cycles,
    }


def mst_leaf_auto(
    n: int,
    pool: Sequence[Sequence[Tuple[float, int]]],
    base_edges: Optional[Set[Edge]] = None,
    *,
    dense_degree_threshold: float = 8.0,
    cycles: int = 3,
    ratio_threshold: float = 1.16,
    g: int = 1,
    graft_strategy: str = "rpapg",
    fk_trees: int = 2,
    f2_floor_source: str = "pool",
    protect_base: bool = False,
    use_2match: bool = True,
    rotated_2match: bool = False,
    t2_2match: bool = False,
    step_penalty: float = 0.15,
    penalty_decay: float = 0.85,
) -> Dict[str, object]:
    """
    Auto-configuring wrapper around `mst_leaf_alternator`:
      - If `base_edges` is dense (`avg_deg >= dense_degree_threshold`, e.g. 10-NN):
        uses `start_with="prune", end_with="prune"`.
      - If `base_edges` is sparse (`base_edges is None` / F_2 or `avg_deg < threshold`, e.g. 5-NN):
        uses `start_with="graft", end_with="graft"`.
    """
    if base_edges is None:
        avg_deg = 2.0 * max(1, fk_trees)  # F_2 has avg_deg ~ 4.0 (sparse)
    else:
        avg_deg = (2.0 * len(base_edges) / n) if n > 0 else 0.0

    if avg_deg >= dense_degree_threshold:
        sw, ew = "prune", "prune"
    else:
        sw, ew = "graft", "graft"

    return mst_leaf_alternator(
        n,
        pool,
        base_edges=base_edges,
        cycles=cycles,
        start_with=sw,
        end_with=ew,
        ratio_threshold=ratio_threshold,
        g=g,
        graft_strategy=graft_strategy,
        fk_trees=fk_trees,
        f2_floor_source=f2_floor_source,
        protect_base=protect_base,
        use_2match=use_2match,
        rotated_2match=rotated_2match,
        t2_2match=t2_2match,
        step_penalty=step_penalty,
        penalty_decay=penalty_decay,
    )
