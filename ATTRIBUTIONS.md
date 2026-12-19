# Attributions & Prior Art

## Datasets (`data/`)
* **RCSB Protein Data Bank (PDB):** Real-world high-dimensional (`15D`, `21D`, `36D`) conformational embeddings in `data/hd_exact_suite.json` were extracted from public-domain (CC0) structures `1CRN`, `1GFL`, `4HHB`, and `6VXX` via translation- and rotation-invariant internal $C_\alpha$ pairwise-distance windows.

## Academic Prior Art & Building Blocks
* **CSLS (Cross-Domain Similarity Local Scaling):** Conneau et al. (2018), *Word Translation Without Parallel Data*; potential-shifted $k$-NN in TSP relates to Jonker & Volgenant (1988).
* **Sparse Neighborhood Graph (SNG) / Vamana `RobustPrune`:** Arya & Mount (1993); Subramanya et al. (2019).
* **Local Intrinsic Dimension MLE:** Levina & Bickel (2004), *Maximum Likelihood Estimation of Intrinsic Dimension*.
* **2-Edge-Connected 2-Forest Skeleton ($F_2 = T_1 \cup T_2$):** Nagamochi & Ibaraki (1992).
* **Held–Karp 1-Tree Subgradient Ascent & $\alpha$-Nearness:** Held & Karp (1970); Helsgaun (2000), *An Effective Implementation of the Lin–Kernighan Traveling Salesman Heuristic (LKH)*.
* **Companion 2D/3D Repository:** [`lensGraft`](https://github.com/sketchbook22/lensGraft) (Delaunay + 2-Pass Empty-Lens / 3D Bipyramid triangulation repair for $d \in \{2, 3\}$).

## AI Assistance Disclosure
* AI coding and research assistants (LLMs) were used extensively in the research exploration, Python/C99 implementation, benchmarking, peer-review critique rounds, and documentation drafting for `mstLeaf`. The human author directed the project and executed the tests and benchmarks, but has not exhaustively audited every line of generated code or every claim. Users should independently verify results before relying on them; the project is provided "AS IS" without warranty under the Apache License 2.0.
