# `mstLeaf`

**MST-Leaf Pruning, Grafting & Lightweight-Rotation Candidate Graphs with Nagamochi–Ibaraki $F_k$ Connectivity**

*(Companion repository to [`lensGraft`](https://github.com/sketchbook22/lensGraft) and [`kBridgeHD`](https://github.com/sketchbook22/kBridgeHD).)*

`mstLeaf` is a metric-agnostic, $O(|E| \log n)$ candidate-graph sparsification and construction library organized into **two tiers**:
1. **Tier 1 — Single-Pass, Zero-Ascent Operators** (`mst_leaf_prune` in Python & C99; `mst_leaf_graft`): zero Held–Karp subgradient ascent, exploiting MST-leaf degree deficits (`mst_deg == 1`) and the Nagamochi–Ibaraki 2-forest $F_2 = T_1 \cup T_2$ (which guarantees zero new Tarjan bridges / 2-edge-connectivity; 2-vertex-connectivity / articulation points are tracked separately via `tarjan_connectivity`).
2. **Tier 2 — Iterative Lightweight-Rotation + `2Match`** (`mst_leaf_alternator`, `mst_leaf_auto`, `mstleaf/matching.py`, `mstleaf/f2.py`): runs 2–3 cycles of discrete degree-potential rotation ($\pi_u \mathrel{+}= p_t \bar{w} (\text{deg}(u) - 2)$) paired with **Rotated-Potential $\alpha_\pi$ Grafting (`RPAPG`)**, pool-level **`full_F2`** floor protection, and **$O(|E| \log |E|)$ Christofides-lite 2-opt odd-vertex matching (`2Match`)**. Unlike Tier 1, Tier 2 uses lightweight iterative degree-potential updates (a 3-cycle discrete proxy for Held–Karp ascent).

---

## Core Operators

- **`mst_leaf_prune` (Tier 1, Python & C99 `backend="c"`):** Single-pass pruning of interior-to-interior non-$F_k$ edges exceeding a threshold under multiplicative ratio $d / B_{\text{MST}}$ or additive 0-ascent $\alpha$-nearness $d - B_{\text{MST}}$.
- **`mst_leaf_graft` (Tier 1):** Single-pass grafting of top-`g` new non-MST chords per MST leaf (`best_csls`, `min_ratio`, `min_alpha`, `nearest_leaf`, `nearest_non_mst`) onto $F_2$ or any base graph (`exclude_base=True`, auto-sorted pool, optional `mst_source="base"`).
- **`mst_leaf_alternator` / `mst_leaf_auto` (Tier 2):** Modular alternating `prune ↔ rotate ↔ graft` loop with composable switches (`graft_strategy="rpapg"`, `f2_floor_source="pool"`, `use_2match=True`, optional `rotated_2match` / `t2_2match`), using shift-invariant additive rotated $\alpha_\pi$ pruning `(w_r - bn) < (ratio_threshold - 1.0) * mw`.

![RPAPG + 2Match Infographic](figures/rpapg_2match_infographic.svg)

---

## 1. Competitive Frontier Across 3 Exact-Certified Suites (`816` Maps, `23,376` Optimal Edges)

Evaluated by [`benchmarks/bench_frontier.py`](benchmarks/bench_frontier.py) across:
- **Official High-D Suite (`216` maps, $n = 26$, `5,616` opt edges):** `16` Real PDB conformational embeddings (`1CRN`, `1GFL`, `4HHB`, `6VXX` in 15D/36D) + `200` synthetic high-D (`Uniform`, `Clustered`, `Manifold2D/3D` in 8D/16D/32D).
- **Large Exact Suite (`360` maps, $n \in \{28, 30, 32, 34, 36, 40\}$, `12,000` opt edges):** 2D, 8D, 16D, 32D (`Uniform`, `Clustered`, `Manifold2D`).
- **Adversarial Joint Suite (`240` maps, $n = 24$, `5,760` opt edges):** Splayed-wing dumbbell clusters designed to trigger Cross-Cluster Core Shadowing (see [`docs/JOINT_MISSES_ANALYSIS.md`](docs/JOINT_MISSES_ANALYSIS.md) and [`docs/RPAPG_2MATCH_REMAINING_MISSES.md`](docs/RPAPG_2MATCH_REMAINING_MISSES.md)).

| Method | Official 216 (`5,616` opt) | Large 360 (`12,000` opt) | Adversarial 240 (`5,760` opt) |
| :--- | :--- | :--- | :--- |
| `Plain 10-NN` | `deg=11.95`, `52` miss, `!2VC=2` | `deg=12.21`, `141` miss, `!2VC=7` | `deg=10.79`, `473` miss, `!2VC=240` |
| `F_2 + Uniform CSLS 5-NN` | `deg=6.01`, `191` miss, `!2VC=64` | `deg=5.87`, `486` miss, `!2VC=119` | `deg=6.40`, `342` miss, `!2VC=210` |
| `HK-Ascent (k=6)` *(C99+Py)* | `deg=7.03`, `55` miss, `!2VC=37` | `deg=7.06`, `72` miss, `!2VC=16` | `deg=7.05`, `92` miss, `!2VC=23` |
| `HK-Ascent (k=7)` *(matched deg)* | `deg=8.19`, `50` miss, `!2VC=31` | `deg=8.29`, `44` miss, `!2VC=3` | `deg=8.18`, `85` miss, `!2VC=20` |
| `kBridgeHD (k=6)` | `deg=7.06`, `72` miss, `!2VC=28` | `deg=7.02`, `117` miss, `!2VC=8` | `deg=7.08`, `149` miss, `!2VC=45` |
| **`mstLeafAlt (10NN, RPAPG+2Match)`** | **`deg=8.47`, `57` miss, `!2VC=0`** | **`deg=7.98`, `136` miss, `!2VC=0`** | **`deg=8.68`, `67` miss, `!2VC=0`** |
| **`mstLeafAlt (10NN + Rot/T2 2Match)`** | **`deg=8.53`, `46` miss, `!2VC=0`** | **`deg=8.06`, `123` miss, `!2VC=0`** | **`deg=8.77`, `58` miss, `!2VC=0`** |
| **`kBridge(6) + mstLeaf(post)`** | **`deg=8.64`, `27` miss, `!2VC=0`** | **`deg=8.51`, `49` miss, `!2VC=0`** | **`deg=8.97`, `47` miss, `!2VC=0`** |
| **`HK(5) + mstLeaf(post)`** | **`deg=7.62`, `29` miss, `!2VC=2`** | **`deg=7.51`, `44` miss, `!2VC=0`** | **`deg=8.04`, `38` miss, `!2VC=1`** |
| **`HK(6) + mstLeaf(post)`** | **`deg=8.61`, `24` miss, `!2VC=0`** | **`deg=8.54`, `30` miss, `!2VC=0`** | **`deg=8.96`, `31` miss, `!2VC=0`** |

![Official High-D Frontier: Sparsity & Speed](figures/pareto_frontier_official_216.svg)

![mstLeaf as a 1-Cycle Post-Processor (Before vs. After across 3 Suites)](figures/pareto_postprocessor_3suites.svg)

---

## Scope, Niches & Known Limitations

- **Where `mstLeaf` wins:**
  - **2-vertex-connectivity repair (`!2VC = 0`) on clustered/adversarial graphs** (`mstLeafAlt (10NN + T2M)` hits `0` non-2VC maps across all 816 exact-certified maps, beating `HK-Ascent (k=7)` on Adversarial 240 in both misses [`75` vs. `85`] and `!2VC` [`0` vs. `20`]).
  - **1-cycle post-processor (`HK(5) + mstLeaf`, `kBridge(6) + mstLeaf`):** Eliminates bridges and cuts `!2VC` failures by 15–20× while boosting recall on clustered/adversarial regimes.
  - **Ultra-fast C99 2EC-safe pruning:** Single-pass C99 `mst_leaf_prune` runs **8.6× faster** than pure-C99 `HK-Ascent` at $n = 2{,}000$ (`30.9 ms` vs. `267.0 ms`) with zero training and arbitrary metric support.
- **Where it trails (honest limits):**
  - **Matched-degree recall on general instances:** `HK-Ascent (k=7)` (`44` misses on Large 360; `+0.580%` ILS gap at $n=2{,}000$) remains stronger than standalone `mstLeafAlt` on general non-adversarial instances.
  - **Tier 2 C99 port & LKH-3 validation:** `mst_leaf_alternator` is currently pure Python (`415.6 ms/map` at $n=2{,}000$, slower than C99 `HK-Ascent`), and large-scale tour quality is evaluated via 2-opt/ILS rather than LKH-3/Concorde.
  - **Sparse-pool disconnection:** At $n = 2{,}000$ (`pool_k = 48`), neither `full_F2` nor `2Match` can invent inter-cluster bridges absent from the initial $k$-NN pool.

---

## 2. Large-Scale Sparse-Pool Benchmark ($n = 2{,}000$, `pool_k = 48`, `15` Maps)

To test outside the small-$n$ complete-graph regime, [`benchmarks/bench_large_scale.py`](benchmarks/bench_large_scale.py) evaluates `15` instances per scale (`5` seeds × `3` regimes: `Uniform_16D`, `Clustered_16D`, `Manifold2D_16D`) using strict candidate-verified 2-opt + double-bridge ILS (`nc` = mean non-candidate fallback edges in final tour) and **pure-C99** `HK-Ascent` (`hk_alpha_knn_sparse_c` with float64 radix sort) for apples-to-apples C99 timing. *(Note: all 5 `Clustered_16D` sparse pools are disconnected across clusters, accounting for the baseline `5/15` `!2EC` counts.)*

| Method ($n = 2{,}000$, `pool_k = 48`, 15 maps) | Avg Deg | `!2EC` / `!2VC` | Mean ILS Gap | Fallback `nc` | Build Time / Map |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Plain 5-NN` (Py) | `7.31` | `5/15` / `6/15` | `+2.698%` | `72.3` | `3.0 ms` |
| `F_2 alone` (Py) | `3.98` | `5/15` / `10/15` | `+4.857%` | `296.2` | `94.4 ms` |
| `F_2 + Uniform CSLS 5-NN` (Py) | `6.58` | `5/15` / `6/15` | `+0.959%` | `44.7` | `114.3 ms` |
| `F_2 + mstLeafGraft(best_csls, g=3)` (Py) | `6.06` | `5/15` / `6/15` | `+1.696%` | `48.1` | `169.4 ms` |
| `F_2 + mstLeafGraft(min_ratio, g=3)` (Py) | `6.34` | `5/15` / `5/15` | `+2.249%` | `62.5` | `185.9 ms` |
| `HK-Ascent alpha-nearness (k=5)` **(C99)** | `6.30` | `5/15` / `5/15` | `+1.685%` | `48.1` | `265.5 ms` |
| `Plain 12-NN` (Py) | `16.95` | `5/15` / `5/15` | `+0.713%` | `11.5` | `6.0 ms` |
| `12-NN + F2+Leaf prune (t=1.20)` **(C99)** | `14.52` | `5/15` / `5/15` | `+0.994%` | `12.0` | **`30.9 ms`** |
| `12-NN + F2-only prune (t=1.50)` **(C99)** | `15.84` | `5/15` / `5/15` | `+0.867%` | `12.6` | `29.3 ms` |
| `HK-Ascent alpha-nearness (k=11)` **(C99)** | `13.89` | `5/15` / `5/15` | `+0.580%` | `10.5` | `244.5 ms` |
| **`HK(5) + mstLeaf(post, protect_base)`** | `8.56` | `5/15` / `5/15` | `+0.850%` | `22.1` | `594.3 ms` |
| **`HK(10) + mstLeaf(post, protect_base)`** | **`14.47`** | `5/15` / `5/15` | **`+0.477%`** | **`9.9`** | `611.2 ms` |
| `mstLeafAlt (12NN, RPAPG+2M)` (Py) | `13.68` | `5/15` / `5/15` | `+0.936%` | `15.5` | `419.9 ms` |

**Honest Takeaways at $n = 2{,}000$:**
- **C99-vs-C99 Speedup:** Single-pass C99 `12-NN + F2+Leaf prune` (`30.9 ms/map`) is **8.6× faster** than pure-C99 `HK-Ascent` (`267.0 ms/map`), while `HK-Ascent (k=11)` achieves the best ILS gap (`+0.580%`) at matched degree (`~13.9–14.5`).
- **Low-Degree Regime (`deg ~ 6.0–6.6`):** `F_2 + Uniform CSLS 5-NN` (`+0.959%`) outperforms both single-pass `mstLeafGraft` variants and `HK-Ascent (k=5)` (`+1.685%`), confirming that on high-D sparse pools single-pass `mstLeafGraft` does not beat uniform CSLS at low degree.

---

## Quick Start

```bash
# 1. Compile C99 libraries (-O3, zero warnings) and run all 12 unit + differential tests
make test

# 2. Reproduce competitive frontier benchmarks & 2-panel Pareto+Speed SVGs
python3 benchmarks/bench_frontier.py

# 3. Reproduce large-scale sparse-pool benchmark (n = 500, 2000; 15 maps/scale)
make bench-large

# 4. Minimal Python usage (Tier 1 C99 prune + Tier 2 mst_leaf_auto)
python3 -c "
import random
from mstleaf import build_exact_pool, mst_leaf_auto, mst_leaf_prune, norm_e, tarjan_connectivity
rng = random.Random(42)
pts = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(40)]
pool = build_exact_pool(pts, pool_k=39)
knn10 = {norm_e(u, v) for u in range(40) for _, v in pool[u][:10]}
res = mst_leaf_auto(40, pool, base_edges=knn10, cycles=3)
comps, bridges, arts = tarjan_connectivity(40, list(res['edges']))
print('mstLeafAuto deg:', 2*len(res['edges'])/40, 'bridges:', len(bridges), 'art_pts:', len(arts))
emap = {norm_e(u, v): d for u in range(40) for d, v in pool[u][:10]}
p_res = mst_leaf_prune(40, emap, ratio_threshold=1.20, fk_trees=2, protect_leaves=True, backend='auto')
print('C99 F2+Leaf pruned:', len(p_res['pruned_edges']), 'kept:', len(p_res['edges']))
"
```

---

## AI Disclosure

AI assistants (large language models) were used extensively throughout this project for research exploration, algorithm ideation, Python and C99 implementation, test and benchmark scripting, figure generation, and technical writing. The human author directed the project and verified the executable tests and benchmarks, but has **not** performed an exhaustive line-by-line human audit of all generated code or claims. This repository is provided **"AS IS"**, without warranty or liability of any kind, under the [Apache License 2.0](LICENSE).

## Zenodo DOI
DOI: 10.5281/zenodo.25401986
https://zenodo.org/records/25401986
