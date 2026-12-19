#!/usr/bin/env python3
"""
Optional ctypes wrapper for the C99 shared library (csrc/libmstleaf.so).
"""

from __future__ import annotations

import ctypes
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

from mstleaf.dsu_bottleneck import Edge

_LIB: Optional[ctypes.CDLL] = None
_TRIED_LOAD = False


def _find_library_path() -> Optional[str]:
    env_path = os.environ.get("MSTLEAF_LIB_PATH")
    if env_path and os.path.isfile(env_path):
        return env_path
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(pkg_dir), "csrc", "libmstleaf.so"),
        os.path.join(pkg_dir, "libmstleaf.so"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True
    path = _find_library_path()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(path)
        lib.ml_mst_leaf_prune_c.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.ml_mst_leaf_prune_c.restype = ctypes.c_int

        lib.ml_tarjan_connectivity_c.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.ml_tarjan_connectivity_c.restype = ctypes.c_int
        _LIB = lib
    except (OSError, AttributeError):
        _LIB = None
    return _LIB


def has_c_backend() -> bool:
    """Return True if csrc/libmstleaf.so is compiled and loadable."""
    return _load_lib() is not None


def c_mst_leaf_prune(
    n: int,
    edge_map: Dict[Edge, float],
    ratio_threshold: float = 1.20,
    fk_trees: int = 2,
    protect_leaves: bool = True,
    score_mode: str = "ratio",
) -> Dict[str, object]:
    """Run ml_mst_leaf_prune_c via ctypes (float64 exact parity with Python)."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("C99 backend csrc/libmstleaf.so is not built. Run `make build`.")
    if score_mode == "ratio":
        sm = 0
    elif score_mode == "additive":
        sm = 1
    else:
        raise ValueError(f"Unknown score_mode: {score_mode!r} (expected 'ratio' or 'additive')")

    items = list(edge_map.items())
    m = len(items)
    eu = (ctypes.c_int32 * max(1, m))(*[e[0] for e, _ in items])
    ev = (ctypes.c_int32 * max(1, m))(*[e[1] for e, _ in items])
    ew = (ctypes.c_double * max(1, m))(*[float(w) for _, w in items])
    keep = (ctypes.c_uint8 * max(1, m))()
    mdeg = (ctypes.c_int32 * max(1, n))()

    rc = lib.ml_mst_leaf_prune_c(
        n,
        m,
        fk_trees,
        float(ratio_threshold),
        1 if protect_leaves else 0,
        sm,
        eu,
        ev,
        ew,
        keep,
        mdeg,
    )
    if rc == -2:
        raise ValueError("Edge endpoint vertex index out of bounds [0, n)")
    if rc != 0:
        raise RuntimeError(f"ml_mst_leaf_prune_c failed with error code {rc}")

    kept: Dict[Edge, float] = {}
    pruned: Set[Edge] = set()
    for i, (e, w) in enumerate(items):
        if keep[i]:
            kept[e] = w
        else:
            pruned.add(e)

    return {
        "edges": set(kept.keys()),
        "edge_map": kept,
        "pruned_edges": pruned,
        "mst_degrees": [int(mdeg[i]) for i in range(n)],
    }


def c_tarjan_connectivity(n: int, edges: Sequence[Edge]) -> Tuple[int, int, int]:
    """Run ml_tarjan_connectivity_c via ctypes. Returns (num_comps, num_bridges, num_art_pts)."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("C99 backend csrc/libmstleaf.so is not built. Run `make build`.")
    m = len(edges)
    eu = (ctypes.c_int32 * max(1, m))(*[e[0] for e in edges])
    ev = (ctypes.c_int32 * max(1, m))(*[e[1] for e in edges])
    ncomps = ctypes.c_int32(0)
    nbridges = ctypes.c_int32(0)
    nart = ctypes.c_int32(0)
    rc = lib.ml_tarjan_connectivity_c(
        n,
        m,
        eu,
        ev,
        ctypes.byref(ncomps),
        ctypes.byref(nbridges),
        ctypes.byref(nart),
    )
    if rc == -2:
        raise ValueError("Edge endpoint vertex index out of bounds [0, n)")
    if rc != 0:
        raise RuntimeError(f"ml_tarjan_connectivity_c failed with error code {rc}")
    return int(ncomps.value), int(nbridges.value), int(nart.value)
