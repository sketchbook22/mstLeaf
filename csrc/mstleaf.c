/*
 * mstleaf.c — Fast C99 Single-Sort Nagamochi-Ibaraki F_k + CompactDSUBottleneck
 *             + MST-Leaf Pruning + Tarjan Bridges & Articulation Points.
 *
 * Uses IEEE-754 float64 weights with a stable 8-pass radix sort so Kruskal
 * tie-breaking matches Python's float64 Timsort identically (including on
 * discrete/integer/grid metrics).
 *
 * Build:
 *   gcc -O3 -shared -fPIC -Wall -Wextra -o csrc/libmstleaf.so csrc/mstleaf.c -lm
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    double w;
    int32_t u;
    int32_t v;
    int32_t idx;
} ml_edge_t;

static inline uint64_t double_to_sort_key(double d) {
    uint64_t bits;
    memcpy(&bits, &d, sizeof(bits));
    uint64_t mask = (bits & 0x8000000000000000ULL)
                        ? 0xFFFFFFFFFFFFFFFFULL
                        : 0x8000000000000000ULL;
    return bits ^ mask;
}

static void radix_sort_edges(ml_edge_t *arr, ml_edge_t *tmp, int m) {
    if (m <= 1) return;
    uint32_t counts[256];
    ml_edge_t *src = arr;
    ml_edge_t *dst = tmp;
    for (int pass = 0; pass < 8; pass++) {
        int shift = pass * 8;
        memset(counts, 0, sizeof(counts));
        for (int i = 0; i < m; i++) {
            uint64_t key = double_to_sort_key(src[i].w);
            counts[(key >> shift) & 0xFFu]++;
        }
        uint32_t sum = 0;
        for (int b = 0; b < 256; b++) {
            uint32_t c = counts[b];
            counts[b] = sum;
            sum += c;
        }
        for (int i = 0; i < m; i++) {
            uint64_t key = double_to_sort_key(src[i].w);
            uint32_t bucket = (key >> shift) & 0xFFu;
            dst[counts[bucket]++] = src[i];
        }
        ml_edge_t *sw = src;
        src = dst;
        dst = sw;
    }
}

static inline int32_t dsu_find_root(const int32_t *parent, int32_t x) {
    while (parent[x] != x) x = parent[x];
    return x;
}

static inline double dsu_bottleneck(
    const int32_t *parent,
    const int32_t *merge_step,
    const double *link_w,
    const int32_t *comp,
    int32_t u,
    int32_t v
) {
    if (u == v) return 0.0;
    if (comp[u] != comp[v]) return DBL_MAX;
    double res = -DBL_MAX;
    while (u != v) {
        if (merge_step[u] < merge_step[v]) {
            if (link_w[u] > res) res = link_w[u];
            u = parent[u];
        } else {
            if (link_w[v] > res) res = link_w[v];
            v = parent[v];
        }
    }
    return res;
}

/*
 * Single-sort F_k + MST-leaf pruning in C99 (float64 exact parity with Python):
 *   score_mode = 0: multiplicative ratio  w / max(B_MST, 1e-12) >= threshold
 *   score_mode = 1: additive 0-ascent alpha-nearness  w - B_MST >= threshold
 *   keep_out[i] = 1 if edge i is kept, 0 if pruned (self-loops are always pruned).
 *   mst_deg_out[u] = degree of vertex u in T_1 = MST(G).
 *
 * Returns:
 *    0 on success
 *   -1 on invalid dimensions / null pointers / OOM
 *   -2 on out-of-bounds vertex index (u or v not in [0, n))
 */
int ml_mst_leaf_prune_c(
    int n,
    int m,
    int k_trees,
    double threshold,
    int protect_leaves,
    int score_mode,
    const int32_t *edge_u,
    const int32_t *edge_v,
    const double *edge_w,
    uint8_t *keep_out,
    int32_t *mst_deg_out
) {
    if (n <= 0 || m < 0 || !mst_deg_out) return -1;
    if (m > 0 && (!edge_u || !edge_v || !edge_w || !keep_out)) return -1;
    if (score_mode != 0 && score_mode != 1) return -1;

    /* Validate vertex bounds before allocating or indexing */
    for (int i = 0; i < m; i++) {
        if (edge_u[i] < 0 || edge_u[i] >= n || edge_v[i] < 0 || edge_v[i] >= n) {
            return -2;
        }
    }

    ml_edge_t *edges = (ml_edge_t *)malloc((size_t)(m > 0 ? m : 1) * sizeof(ml_edge_t));
    ml_edge_t *tmp = (ml_edge_t *)malloc((size_t)(m > 0 ? m : 1) * sizeof(ml_edge_t));
    uint8_t *in_fk = (uint8_t *)calloc((size_t)(m > 0 ? m : 1), sizeof(uint8_t));
    int32_t *t1_par = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *t1_rank = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *t1_step = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    double *t1_lw = (double *)malloc((size_t)n * sizeof(double));
    int32_t *t1_comp = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *root_map = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *par = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *rnk = (int32_t *)malloc((size_t)n * sizeof(int32_t));

    if (!edges || !tmp || !in_fk || !t1_par || !t1_rank || !t1_step ||
        !t1_lw || !t1_comp || !root_map || !par || !rnk) {
        free(edges); free(tmp); free(in_fk); free(t1_par); free(t1_rank);
        free(t1_step); free(t1_lw); free(t1_comp); free(root_map); free(par); free(rnk);
        return -1;
    }

    /* Filter out self-loops from Kruskal passes */
    int m_valid = 0;
    for (int i = 0; i < m; i++) {
        if (edge_u[i] == edge_v[i]) continue;
        edges[m_valid].w = edge_w[i];
        edges[m_valid].u = edge_u[i];
        edges[m_valid].v = edge_v[i];
        edges[m_valid].idx = i;
        m_valid++;
    }
    radix_sort_edges(edges, tmp, m_valid);

    /* Pass 1: T_1 = MST(G) + CompactDSUBottleneck + mst_deg_out */
    for (int i = 0; i < n; i++) {
        t1_par[i] = i;
        t1_rank[i] = 0;
        t1_step[i] = 1000000000;
        t1_lw[i] = DBL_MAX;
        root_map[i] = -1;
        mst_deg_out[i] = 0;
    }
    int step = 0;
    int target = n - 1;
    for (int i = 0; i < m_valid && step < target; i++) {
        int32_t ru = dsu_find_root(t1_par, edges[i].u);
        int32_t rv = dsu_find_root(t1_par, edges[i].v);
        if (ru != rv) {
            step++;
            if (t1_rank[ru] < t1_rank[rv]) {
                int32_t sw = ru; ru = rv; rv = sw;
            }
            t1_par[rv] = ru;
            t1_lw[rv] = edges[i].w;
            t1_step[rv] = step;
            if (t1_rank[ru] == t1_rank[rv]) t1_rank[ru]++;
            mst_deg_out[edges[i].u]++;
            mst_deg_out[edges[i].v]++;
            if (k_trees >= 1) in_fk[edges[i].idx] = 1;
        }
    }
    int ncomps = 0;
    for (int i = 0; i < n; i++) {
        int32_t r = dsu_find_root(t1_par, i);
        if (root_map[r] == -1) root_map[r] = ncomps++;
        t1_comp[i] = root_map[r];
    }

    /* Passes 2..k_trees: T_2 .. T_k */
    for (int t = 2; t <= k_trees; t++) {
        for (int i = 0; i < n; i++) { par[i] = i; rnk[i] = 0; }
        step = 0;
        for (int i = 0; i < m_valid && step < target; i++) {
            if (in_fk[edges[i].idx]) continue;
            int32_t ru = dsu_find_root(par, edges[i].u);
            int32_t rv = dsu_find_root(par, edges[i].v);
            if (ru != rv) {
                if (rnk[ru] < rnk[rv]) { int32_t sw = ru; ru = rv; rv = sw; }
                par[rv] = ru;
                if (rnk[ru] == rnk[rv]) rnk[ru]++;
                in_fk[edges[i].idx] = 1;
                step++;
            }
        }
    }

    /* Prune interior-to-interior non-F_k edges exceeding threshold */
    for (int i = 0; i < m; i++) {
        int32_t u = edge_u[i], v = edge_v[i];
        if (u == v) {
            keep_out[i] = 0;
            continue;
        }
        if (in_fk[i]) {
            keep_out[i] = 1;
            continue;
        }
        if (protect_leaves && (mst_deg_out[u] == 1 || mst_deg_out[v] == 1)) {
            keep_out[i] = 1;
            continue;
        }
        double bn = dsu_bottleneck(t1_par, t1_step, t1_lw, t1_comp, u, v);
        if (score_mode == 0) {
            double denom = (bn > 1e-12) ? bn : 1e-12;
            keep_out[i] = (edge_w[i] / denom >= threshold) ? 0 : 1;
        } else {
            keep_out[i] = (edge_w[i] - bn >= threshold) ? 0 : 1;
        }
    }

    free(edges); free(tmp); free(in_fk); free(t1_par); free(t1_rank);
    free(t1_step); free(t1_lw); free(t1_comp); free(root_map); free(par); free(rnk);
    return 0;
}

/*
 * Iterative Tarjan O(|V| + |E|) connected-components, bridges (2-edge-connectivity),
 * and articulation-points (2-vertex-connectivity) detector.
 *
 * Returns:
 *    0 on success
 *   -1 on invalid arguments / OOM
 *   -2 on out-of-bounds vertex index
 */
int ml_tarjan_connectivity_c(
    int n,
    int m,
    const int32_t *edge_u,
    const int32_t *edge_v,
    int32_t *num_comps_out,
    int32_t *num_bridges_out,
    int32_t *num_art_pts_out
) {
    if (n <= 0 || m < 0 || !num_comps_out || !num_bridges_out || !num_art_pts_out) return -1;
    if (m > 0 && (!edge_u || !edge_v)) return -1;

    int32_t *deg = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    if (!deg) return -1;

    int64_t total_adj = 0;
    for (int i = 0; i < m; i++) {
        int32_t u = edge_u[i], v = edge_v[i];
        if (u < 0 || u >= n || v < 0 || v >= n) {
            free(deg);
            return -2;
        }
        if (u != v) {
            deg[u]++;
            deg[v]++;
            total_adj += 2;
        }
    }

    int32_t *offsets = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    int32_t *cursor = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *adj = (int32_t *)malloc((size_t)(total_adj > 0 ? total_adj : 1) * sizeof(int32_t));
    int32_t *disc = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *low = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *children = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    uint8_t *is_art = (uint8_t *)calloc((size_t)n, sizeof(uint8_t));
    int32_t *st_u = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *st_par = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *st_idx = (int32_t *)malloc((size_t)n * sizeof(int32_t));

    if (!offsets || !cursor || !adj || !disc || !low || !children ||
        !is_art || !st_u || !st_par || !st_idx) {
        free(deg); free(offsets); free(cursor); free(adj); free(disc); free(low);
        free(children); free(is_art); free(st_u); free(st_par); free(st_idx);
        return -1;
    }

    offsets[0] = 0;
    for (int i = 0; i < n; i++) {
        offsets[i + 1] = offsets[i] + deg[i];
        cursor[i] = offsets[i];
        disc[i] = -1;
    }
    for (int i = 0; i < m; i++) {
        int32_t u = edge_u[i], v = edge_v[i];
        if (u != v) {
            adj[cursor[u]++] = v;
            adj[cursor[v]++] = u;
        }
    }

    int32_t timer = 0;
    int32_t comps = 0;
    int32_t bridges = 0;

    for (int start = 0; start < n; start++) {
        if (disc[start] != -1) continue;
        comps++;
        disc[start] = low[start] = timer++;
        int top = 0;
        st_u[0] = start;
        st_par[0] = -1;
        st_idx[0] = offsets[start];

        while (top >= 0) {
            int32_t u = st_u[top];
            int32_t par = st_par[top];
            int32_t idx = st_idx[top];

            if (idx < offsets[u + 1]) {
                st_idx[top] = idx + 1;
                int32_t v = adj[idx];
                if (v == par) continue;
                if (disc[v] == -1) {
                    children[u]++;
                    disc[v] = low[v] = timer++;
                    top++;
                    st_u[top] = v;
                    st_par[top] = u;
                    st_idx[top] = offsets[v];
                } else {
                    if (disc[v] < low[u]) low[u] = disc[v];
                }
            } else {
                top--;
                if (par != -1) {
                    if (low[u] < low[par]) low[par] = low[u];
                    if (low[u] > disc[par]) bridges++;
                    if (low[u] >= disc[par]) is_art[par] = 1;
                }
            }
        }
        is_art[start] = (children[start] >= 2) ? 1 : 0;
    }

    int32_t art_pts = 0;
    for (int i = 0; i < n; i++) {
        if (is_art[i]) art_pts++;
    }

    *num_comps_out = comps;
    *num_bridges_out = bridges;
    *num_art_pts_out = art_pts;

    free(deg); free(offsets); free(cursor); free(adj); free(disc); free(low);
    free(children); free(is_art); free(st_u); free(st_par); free(st_idx);
    return 0;
}
