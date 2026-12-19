#!/usr/bin/env python3
"""
Unit & regression test suite for mstLeaf (unittest / pytest compatible).
"""

from __future__ import annotations

import ctypes
import math
import os
import random
import unittest

from mstleaf import (
    CompactDSUBottleneck,
    build_exact_pool,
    build_fk_floor,
    c_mst_leaf_prune,
    c_tarjan_connectivity,
    count_articulation_points,
    count_tarjan_bridges,
    dist_euclidean,
    find_articulation_points,
    has_c_backend,
    mst_leaf_alternator,
    mst_leaf_auto,
    mst_leaf_graft,
    mst_leaf_prune,
    nagamochi_ibaraki_f2,
    nagamochi_ibaraki_fk,
    norm_e,
    odd_vertex_2opt_matching,
    tarjan_connectivity,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestMSTLeaf(unittest.TestCase):
    def test_f2_preserves_2_edge_connectivity(self) -> None:
        weighted = [(1.0, 0, 1), (1.0, 1, 2), (1.0, 2, 3), (1.0, 3, 0), (2.0, 0, 2)]
        _, f2, _ = nagamochi_ibaraki_f2(4, weighted)
        self.assertEqual(count_tarjan_bridges(4, list(f2)), (1, 0))
        self.assertEqual(count_articulation_points(4, list(f2)), (1, 0))

    def test_bowtie_2ec_but_not_2vc(self) -> None:
        """Two triangles sharing vertex 2: 0 bridges (2EC), 1 articulation point (not 2VC)."""
        edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)]
        comps, bridges, arts = tarjan_connectivity(5, edges)
        self.assertEqual(comps, 1)
        self.assertEqual(bridges, [])
        self.assertEqual(arts, [2])
        self.assertEqual(find_articulation_points(5, edges), (1, [2]))
        if has_c_backend():
            self.assertEqual(c_tarjan_connectivity(5, edges), (1, 0, 1))

    def test_already_sorted_matches_unsorted(self) -> None:
        rng = random.Random(123)
        n = 25
        pts = [[rng.gauss(0.0, 1.0) for _ in range(6)] for _ in range(n)]
        pool = build_exact_pool(pts, pool_k=15)
        emap = {norm_e(u, v): d for u in range(n) for d, v in pool[u]}
        weighted = [(w, u, v) for (u, v), w in emap.items()]
        dsu_a = CompactDSUBottleneck(n, weighted, already_sorted=False)
        dsu_b = CompactDSUBottleneck(n, sorted(weighted, key=lambda x: x[0]), already_sorted=True)
        self.assertEqual(dsu_a.mst_edges, dsu_b.mst_edges)
        for u in range(n):
            for v in range(u + 1, n):
                self.assertAlmostEqual(dsu_a.bottleneck(u, v), dsu_b.bottleneck(u, v), places=12)

    def test_mst_leaf_prune_preserves_2ec_and_protects_leaves(self) -> None:
        rng = random.Random(42)
        n = 40
        pts = [[rng.gauss(0.0, 1.0) for _ in range(12)] for _ in range(n)]
        pool = build_exact_pool(pts, pool_k=20)
        emap = {norm_e(u, v): d for u in range(n) for d, v in pool[u]}
        self.assertEqual(count_tarjan_bridges(n, list(emap.keys())), (1, 0))

        res = mst_leaf_prune(n, emap, ratio_threshold=1.15, fk_trees=2, protect_leaves=True)
        self.assertEqual(count_tarjan_bridges(n, list(res["edges"])), (1, 0))
        self.assertGreater(len(res["pruned_edges"]), 0)

        # No pruned edge should be incident to an MST leaf
        deg = res["mst_degrees"]
        for u, v in res["pruned_edges"]:
            self.assertGreaterEqual(deg[u], 2)
            self.assertGreaterEqual(deg[v], 2)

    def test_mst_leaf_graft_strategies_and_semantics(self) -> None:
        rng = random.Random(7)
        n = 30
        pts = [[rng.gauss(0.0, 1.0) for _ in range(16)] for _ in range(n)]
        pool = build_exact_pool(pts, pool_k=29)
        for strat in ("best_csls", "min_ratio", "min_alpha", "nearest_leaf", "nearest_non_mst"):
            res = mst_leaf_graft(n, pool, base_edges=None, g=2, strategy=strat, fk_trees=2)
            self.assertEqual(count_tarjan_bridges(n, list(res["edges"])), (1, 0))
            self.assertTrue(res["fk_edges"].issubset(res["edges"]))

        # exclude_base=True adds strictly more (or equal) new edges than exclude_base=False
        r_excl = mst_leaf_graft(n, pool, base_edges=None, g=1, strategy="best_csls", exclude_base=True)
        r_union = mst_leaf_graft(n, pool, base_edges=None, g=1, strategy="best_csls", exclude_base=False)
        self.assertGreaterEqual(len(r_excl["new_edges"]), len(r_union["new_edges"]))
        # Every grafted edge under exclude_base=True is genuinely new (not in base)
        self.assertEqual(r_excl["grafted_edges"], r_excl["new_edges"])

        # Unsorted pool produces identical results to sorted pool
        shuffled_pool = [list(row) for row in pool]
        for row in shuffled_pool:
            rng.shuffle(row)
        for strat in ("best_csls", "nearest_non_mst"):
            r_sorted = mst_leaf_graft(n, pool, base_edges=None, g=2, strategy=strat)
            r_shuf = mst_leaf_graft(n, shuffled_pool, base_edges=None, g=2, strategy=strat)
            self.assertEqual(r_sorted["edges"], r_shuf["edges"])

        # mst_source="base" uses only base_edges for T_1
        knn5 = {norm_e(u, v) for u in range(n) for _, v in pool[u][:5]}
        r_base = mst_leaf_graft(n, pool, base_edges=knn5, g=2, strategy="min_ratio", mst_source="base")
        self.assertTrue(r_base["t1_edges"].issubset(knn5))

    def test_c99_prune_matches_python_continuous_and_additive(self) -> None:
        if not has_c_backend():
            self.skipTest("csrc/libmstleaf.so not built")
        rng = random.Random(99)
        n = 35
        pts = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(n)]
        pool = build_exact_pool(pts, pool_k=20)
        emap = {norm_e(u, v): d for u in range(n) for d, v in pool[u]}

        for score_mode, thr in (("ratio", 1.20), ("additive", 0.50)):
            py_res = mst_leaf_prune(
                n, emap, ratio_threshold=thr, fk_trees=2, protect_leaves=True, score_mode=score_mode, backend="python"
            )
            c_res = mst_leaf_prune(
                n, emap, ratio_threshold=thr, fk_trees=2, protect_leaves=True, score_mode=score_mode, backend="c"
            )
            self.assertEqual(c_res["edges"], py_res["edges"])
            self.assertEqual(c_res["mst_degrees"], py_res["mst_degrees"])

    def test_c99_tie_breaking_matches_python_on_integer_grid(self) -> None:
        """Verify float64 stable radix sort matches Python Timsort on tied integer weights."""
        if not has_c_backend():
            self.skipTest("csrc/libmstleaf.so not built")
        # 5x5 integer Manhattan grid has massive edge-weight ties (weights 1, 2, 3, ...)
        pts = [(x, y) for x in range(5) for y in range(5)]
        n = len(pts)
        emap = {}
        for i in range(n):
            for j in range(i + 1, n):
                d = float(abs(pts[i][0] - pts[j][0]) + abs(pts[i][1] - pts[j][1]))
                if d <= 4.0:
                    emap[(i, j)] = d
        py_res = mst_leaf_prune(n, emap, ratio_threshold=1.50, fk_trees=2, protect_leaves=True, backend="python")
        c_res = mst_leaf_prune(n, emap, ratio_threshold=1.50, fk_trees=2, protect_leaves=True, backend="c")
        self.assertEqual(c_res["edges"], py_res["edges"])
        self.assertEqual(c_res["mst_degrees"], py_res["mst_degrees"])

    def test_self_loops_pruned_and_bounds_checked(self) -> None:
        emap = {(0, 1): 1.0, (1, 2): 1.0, (2, 0): 1.0, (0, 0): 0.0, (2, 2): 0.0}
        py_res = mst_leaf_prune(3, emap, ratio_threshold=1.20, fk_trees=2, protect_leaves=True, backend="python")
        self.assertNotIn((0, 0), py_res["edges"])
        self.assertNotIn((2, 2), py_res["edges"])
        self.assertIn((0, 0), py_res["pruned_edges"])

        if has_c_backend():
            c_res = c_mst_leaf_prune(3, emap, ratio_threshold=1.20, fk_trees=2, protect_leaves=True)
            self.assertEqual(c_res["edges"], py_res["edges"])
            self.assertNotIn((0, 0), c_res["edges"])

            # Out-of-bounds vertex indices must raise ValueError (C returns -2)
            with self.assertRaises(ValueError):
                c_mst_leaf_prune(3, {(0, 5): 1.0}, ratio_threshold=1.20)
            with self.assertRaises(ValueError):
                c_mst_leaf_prune(3, {(-1, 1): 1.0}, ratio_threshold=1.20)
            with self.assertRaises(ValueError):
                c_tarjan_connectivity(3, [(0, 3)])

    def test_exact_tsp_bb_differential_against_held_karp(self) -> None:
        """
        Differential test: cross-check solve_onetree_bb_direct_c against
        exact bitmask DP solve_held_karp_c across randomized instances n in [10, 16].
        """
        so_path = os.path.join(REPO_ROOT, "csrc", "libexact_tsp.so")
        if not os.path.isfile(so_path):
            self.skipTest("csrc/libexact_tsp.so not built")
        lib = ctypes.CDLL(so_path)
        lib.solve_held_karp_c.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.solve_held_karp_c.restype = ctypes.c_int

        lib.solve_onetree_bb_direct_c.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_long),
        ]
        lib.solve_onetree_bb_direct_c.restype = ctypes.c_int

        lib.solve_onetree_bb_restricted_c.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_long),
        ]
        lib.solve_onetree_bb_restricted_c.restype = ctypes.c_int

        rng = random.Random(2026)
        for n in (10, 12, 14, 16, 18):
            dims = (16,) if n == 18 else (3, 16)
            for dim in dims:
                pts = [[rng.gauss(0.0, 10.0) for _ in range(dim)] for _ in range(n)]
                flat = [0.0] * (n * n)
                for i in range(n):
                    for j in range(i + 1, n):
                        d = dist_euclidean(pts[i], pts[j])
                        flat[i * n + j] = d
                        flat[j * n + i] = d
                dmat = (ctypes.c_double * (n * n))(*flat)

                hk_tour = (ctypes.c_int * n)()
                hk_len = ctypes.c_double(0.0)
                rc_hk = lib.solve_held_karp_c(n, dmat, hk_tour, ctypes.byref(hk_len))
                self.assertEqual(rc_hk, 1)

                bb_tour = (ctypes.c_int * n)()
                bb_len = ctypes.c_double(0.0)
                bb_nodes = ctypes.c_long(0)
                rc_bb = lib.solve_onetree_bb_direct_c(
                    n, dmat, 200000, bb_tour, ctypes.byref(bb_len), ctypes.byref(bb_nodes)
                )
                self.assertEqual(rc_bb, 1)
                self.assertAlmostEqual(bb_len.value, hk_len.value, places=5)

                # Verify returned tour is a valid Hamiltonian cycle matching bb_len
                t_list = [int(bb_tour[i]) for i in range(n)]
                self.assertEqual(sorted(t_list), list(range(n)))
                recomp = sum(flat[t_list[i] * n + t_list[(i + 1) % n]] for i in range(n))
                self.assertAlmostEqual(recomp, bb_len.value, places=5)

        # Verify restricted solver detects infeasibility on a bowtie graph (articulation point)
        n = 5
        flat5 = [0.0] * (n * n)
        allowed5 = [0] * (n * n)
        for u, v in [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)]:
            flat5[u * n + v] = flat5[v * n + u] = 1.0
            allowed5[u * n + v] = allowed5[v * n + u] = 1
        dmat5 = (ctypes.c_double * (n * n))(*flat5)
        amat5 = (ctypes.c_uint8 * (n * n))(*allowed5)
        tour5 = (ctypes.c_int * n)()
        len5 = ctypes.c_double(0.0)
        nodes5 = ctypes.c_long(0)
        rc_inf = lib.solve_onetree_bb_restricted_c(
            n, dmat5, amat5, 10000, tour5, ctypes.byref(len5), ctypes.byref(nodes5)
        )
        self.assertEqual(rc_inf, 2)  # proven infeasible

    def test_mst_leaf_alternator_and_auto(self) -> None:
        rng = random.Random(314)
        n = 30
        pts = [[rng.gauss(0.0, 1.0) for _ in range(12)] for _ in range(n)]
        pool = build_exact_pool(pts, pool_k=29)
        knn10 = {norm_e(u, v) for u in range(n) for _, v in pool[u][:10]}
        knn4 = {norm_e(u, v) for u in range(n) for _, v in pool[u][:4]}

        # Dense base -> mst_leaf_auto selects start_with='prune', end_with='prune'
        res_dense = mst_leaf_auto(n, pool, base_edges=knn10, cycles=3)
        self.assertEqual(res_dense["start_with"], "prune")
        self.assertEqual(res_dense["end_with"], "prune")
        self.assertEqual(count_tarjan_bridges(n, list(res_dense["edges"])), (1, 0))
        self.assertTrue(res_dense["fk_edges"].issubset(res_dense["edges"]))
        self.assertLess(len(res_dense["edges"]), len(knn10))

        # Sparse base (F_2 or 4-NN) -> mst_leaf_auto selects start_with='graft', end_with='graft'
        res_f2 = mst_leaf_auto(n, pool, base_edges=None, cycles=2)
        self.assertEqual(res_f2["start_with"], "graft")
        self.assertEqual(res_f2["end_with"], "graft")
        self.assertEqual(count_tarjan_bridges(n, list(res_f2["edges"])), (1, 0))
        self.assertGreater(len(res_f2["edges"]), len(res_f2["fk_edges"]))

        res_sparse = mst_leaf_auto(n, pool, base_edges=knn4, cycles=2)
        self.assertEqual(res_sparse["start_with"], "graft")
        self.assertEqual(res_sparse["end_with"], "graft")

        # protect_base=True guarantees strictly monotonic recall (never drops base_edges)
        res_prot = mst_leaf_alternator(
            n, pool, base_edges=knn4, cycles=1, start_with="graft", end_with="graft", protect_base=True
        )
        self.assertTrue(knn4.issubset(res_prot["edges"]))
        self.assertEqual(count_tarjan_bridges(n, list(res_prot["edges"])), (1, 0))

        # Direct mst_leaf_alternator call with composable switches (RPAPG, 2Match, rotated_2match, t2_2match, full_F2)
        res_alt = mst_leaf_alternator(
            n, pool, base_edges=knn10, cycles=2, graft_strategy="rpapg", f2_floor_source="pool", use_2match=True, rotated_2match=True
        )
        self.assertEqual(count_tarjan_bridges(n, list(res_alt["edges"])), (1, 0))

        res_t2 = mst_leaf_alternator(
            n, pool, base_edges=knn10, cycles=2, graft_strategy="min_ratio", f2_floor_source="base", use_2match=True, t2_2match=True
        )
        self.assertEqual(count_tarjan_bridges(n, list(res_t2["edges"])), (1, 0))

    def test_2match_and_fk_floor_modules(self) -> None:
        # 4-vertex path 0-1-2-3: odd vertices are {0, 3}, 2Match must pair (0, 3)
        emap = {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0, (0, 3): 2.5, (0, 2): 1.8, (1, 3): 1.8}
        matched = odd_vertex_2opt_matching(4, [(0, 1), (1, 2), (2, 3)], emap)
        self.assertEqual(set(matched.keys()), {(0, 3)})

        # Pool-level full_F2 floor rescues disconnected base_edges
        t1_f, fk_f, fk_floor, em, _ = build_fk_floor(4, emap, base_edges={(0, 1), (2, 3)}, floor_source="pool")
        self.assertEqual(count_tarjan_bridges(4, list(fk_floor)), (1, 0))
        self.assertTrue(fk_f.issubset(set(em.keys())))

    def test_alternator_safe_under_negative_potentials_and_sparse_2match(self) -> None:
        """Verify additive rotated alpha_pi pruning stays well-behaved when bn <= 0."""
        rng = random.Random(77)
        n = 24
        pts = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(n)]
        pool = build_exact_pool(pts, pool_k=12)
        knn10 = {norm_e(u, v) for u in range(n) for _, v in pool[u][:10]}
        # Large step_penalty forces strongly negative potentials pi[u] and bn <= 0
        res = mst_leaf_alternator(
            n, pool, base_edges=knn10, cycles=4, step_penalty=2.5, ratio_threshold=1.10
        )
        self.assertTrue(any(p < 0.0 for p in res["potentials"]))
        self.assertEqual(count_tarjan_bridges(n, list(res["edges"])), (1, 0))
        self.assertTrue(res["fk_edges"].issubset(res["edges"]))

        # Sparse 2Match must only emit edges present in edge_map (never invent O(n^2) edges)
        sparse_emap = {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0, (0, 2): 1.5}
        matched = odd_vertex_2opt_matching(4, [(0, 1), (1, 2), (2, 3)], sparse_emap)
        self.assertTrue(set(matched.keys()).issubset(set(sparse_emap.keys())))


if __name__ == "__main__":
    unittest.main()
