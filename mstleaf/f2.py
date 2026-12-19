#!/usr/bin/env python3
"""
Nagamochi-Ibaraki F_k Connectivity Floor Helpers (`full_F2` vs `base_F2`).
"""

from __future__ import annotations

from typing import Dict, Optional, Set, Tuple

from mstleaf.dsu_bottleneck import (
    CompactDSUBottleneck,
    Edge,
    nagamochi_ibaraki_f2,
    nagamochi_ibaraki_fk,
    norm_e,
)


def build_fk_floor(
    n: int,
    full_emap: Dict[Edge, float],
    base_edges: Optional[Set[Edge]] = None,
    *,
    fk_trees: int = 2,
    floor_source: str = "pool",
) -> Tuple[Set[Edge], Set[Edge], Set[Edge], Dict[Edge, float], CompactDSUBottleneck]:
    """
    Initialize the working edge map and protected F_k connectivity floor.

    Parameters:
      - `floor_source`:
          * `"pool"` (default): computes `full_F2` on `full_emap` and unions it into
            both the working edge map `em` and `fk_floor` (prevents losing inter-cluster
            F_2 bridges when `base_edges` is disconnected).
          * `"base"`: computes `fk_floor` strictly on `base_edges` (legacy behavior).

    Returns `(t1_full, f2_full, fk_floor, em, dsu_init)`.
    """
    if floor_source not in ("pool", "base"):
        raise ValueError(f"Unknown floor_source: {floor_source!r} (expected 'pool' or 'base')")

    k = max(1, fk_trees)
    t1_full, fk_full, _ = nagamochi_ibaraki_fk(
        n, [(w, u, v) for (u, v), w in full_emap.items()], k_trees=k
    )

    if base_edges is None:
        init_base = set(fk_full)
    else:
        init_base = {norm_e(u, v) for u, v in base_edges if u != v and norm_e(u, v) in full_emap}

    em: Dict[Edge, float] = {e: full_emap[e] for e in init_base}

    if floor_source == "pool":
        for e in fk_full:
            em[e] = full_emap[e]
        fk_floor = set(fk_full)
        dsu_init = CompactDSUBottleneck(n, [(w, u, v) for (u, v), w in em.items()])
    else:
        _, fk_floor, dsu_init = nagamochi_ibaraki_fk(
            n, [(w, u, v) for (u, v), w in em.items()], k_trees=k
        )

    return t1_full, fk_full, fk_floor, em, dsu_init


__all__ = [
    "build_fk_floor",
    "nagamochi_ibaraki_f2",
    "nagamochi_ibaraki_fk",
]
