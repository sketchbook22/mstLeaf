/*
 * large_scale_bench.c — Fast C99 helpers for large-scale sparse-pool TSP candidate benchmarks
 *                       (n = 500 .. 5,000, realistic sparse pool_k = 32 or 64).
 *
 * Provides:
 *   1. build_knn_pool_c: exact Euclidean k-NN pool in O(n^2 d) C99.
 *   2. solve_candidate_ils_c: LKH-style candidate-list-restricted 2-opt + double-bridge ILS
 *      that verifies BOTH newly closed edges (a, c) and (b, d) against the candidate CSR
 *      (never increasing non-candidate edges during 2-opt) and reports exact fallback count
 *      `non_cand_out`.
 *   3. hk_alpha_knn_sparse_c: pure-C99 sparse Held-Karp 1-tree subgradient ascent (with
 *      8-pass float64 radix sort) + C99 CompactDSUBottleneck + top-k alpha-nearness selection
 *      for fair C99-vs-C99 runtime comparisons.
 *
 * Build:
 *   gcc -O3 -shared -fPIC -Wall -Wextra -o csrc/liblarge_bench.so csrc/large_scale_bench.c -lm
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline double dist_nd(const double *pts, int dim, int i, int j) {
    const double *a = pts + (size_t)i * (size_t)dim;
    const double *b = pts + (size_t)j * (size_t)dim;
    double s = 0.0;
    for (int d = 0; d < dim; d++) {
        double diff = a[d] - b[d];
        s += diff * diff;
    }
    return sqrt(s);
}

int build_knn_pool_c(
    int n,
    int dim,
    int pool_k,
    const double *pts,
    int32_t *nbr_out,
    double *dist_out
) {
    if (n <= 1 || dim <= 0 || pool_k <= 0 || pool_k >= n || !pts || !nbr_out || !dist_out) {
        return -1;
    }

    int32_t *cur_nbr = (int32_t *)malloc((size_t)pool_k * sizeof(int32_t));
    double *cur_dist = (double *)malloc((size_t)pool_k * sizeof(double));
    if (!cur_nbr || !cur_dist) {
        free(cur_nbr);
        free(cur_dist);
        return -1;
    }

    for (int i = 0; i < n; i++) {
        int filled = 0;
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            double d = dist_nd(pts, dim, i, j);
            if (filled < pool_k) {
                int pos = filled++;
                while (pos > 0 && cur_dist[pos - 1] > d) {
                    cur_dist[pos] = cur_dist[pos - 1];
                    cur_nbr[pos] = cur_nbr[pos - 1];
                    pos--;
                }
                cur_dist[pos] = d;
                cur_nbr[pos] = j;
            } else if (d < cur_dist[pool_k - 1]) {
                int pos = pool_k - 1;
                while (pos > 0 && cur_dist[pos - 1] > d) {
                    cur_dist[pos] = cur_dist[pos - 1];
                    cur_nbr[pos] = cur_nbr[pos - 1];
                    pos--;
                }
                cur_dist[pos] = d;
                cur_nbr[pos] = j;
            }
        }
        memcpy(nbr_out + (size_t)i * (size_t)pool_k, cur_nbr, (size_t)pool_k * sizeof(int32_t));
        memcpy(dist_out + (size_t)i * (size_t)pool_k, cur_dist, (size_t)pool_k * sizeof(double));
    }

    free(cur_nbr);
    free(cur_dist);
    return 0;
}

/* ---------------- Strict Candidate-List-Restricted 2-opt + ILS ---------------- */

/* Requires each vertex's CSR neighbor list adj_nbr[adj_off[u]..adj_off[u+1]) to be sorted ascending. */
static inline int has_cand_edge(const int32_t *adj_off, const int32_t *adj_nbr, int u, int v) {
    int lo = adj_off[u];
    int hi = adj_off[u + 1] - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        int x = adj_nbr[mid];
        if (x == v) return 1;
        if (x < v) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

static int count_non_cand_edges(int n, const int32_t *adj_off, const int32_t *adj_nbr, const int *tour) {
    int nc = 0;
    for (int i = 0; i < n; i++) {
        int u = tour[i];
        int v = tour[(i + 1 == n) ? 0 : i + 1];
        if (!has_cand_edge(adj_off, adj_nbr, u, v)) nc++;
    }
    return nc;
}

static void run_candidate_2opt(
    int n,
    int dim,
    const double *pts,
    const int32_t *adj_off,
    const int32_t *adj_nbr,
    int *tour,
    int *pos_of
) {
    for (int i = 0; i < n; i++) pos_of[tour[i]] = i;

    int improved = 1;
    int passes = 0;
    while (improved && passes < 50) {
        improved = 0;
        passes++;
        for (int idx_a = 0; idx_a < n; idx_a++) {
            int a = tour[idx_a];
            int idx_b = (idx_a + 1 == n) ? 0 : idx_a + 1;
            int b = tour[idx_b];
            double dab = dist_nd(pts, dim, a, b);
            int ab_in = has_cand_edge(adj_off, adj_nbr, a, b);

            for (int e = adj_off[a]; e < adj_off[a + 1]; e++) {
                int c = adj_nbr[e];
                if (c == b) continue;
                int idx_c = pos_of[c];
                int idx_d = (idx_c + 1 == n) ? 0 : idx_c + 1;
                int d = tour[idx_d];
                if (d == a || c == a) continue;

                /* Strict candidate check: never introduce a new non-candidate edge (b, d)
                 * unless at least one of the replaced edges (a, b) or (c, d) was non-candidate. */
                int bd_in = has_cand_edge(adj_off, adj_nbr, b, d);
                int cd_in = has_cand_edge(adj_off, adj_nbr, c, d);
                int old_non_cand = (!ab_in) + (!cd_in);
                int new_non_cand = (!bd_in); /* (a, c) is guaranteed in adj_nbr[a] */
                if (new_non_cand > old_non_cand) continue;

                double dac = dist_nd(pts, dim, a, c);
                double dcd = dist_nd(pts, dim, c, d);
                double dbd = dist_nd(pts, dim, b, d);
                /* Prefer reducing non-candidate fallback edges first, then tour length */
                int accept = (new_non_cand < old_non_cand) || (dac + dbd < dab + dcd - 1e-9);
                if (accept) {
                    int seg_len = (idx_c - idx_b + n) % n + 1;
                    if (seg_len < n - 1) {
                        int l = idx_b;
                        int r = idx_c;
                        for (int k = 0; k < seg_len / 2; k++) {
                            int tmp = tour[l];
                            tour[l] = tour[r];
                            tour[r] = tmp;
                            pos_of[tour[l]] = l;
                            pos_of[tour[r]] = r;
                            l = (l + 1 == n) ? 0 : l + 1;
                            r = (r == 0) ? n - 1 : r - 1;
                        }
                        improved = 1;
                        break;
                    }
                }
            }
        }
    }
}

static double eval_tour_len(int n, int dim, const double *pts, const int *tour) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        s += dist_nd(pts, dim, tour[i], tour[(i + 1 == n) ? 0 : i + 1]);
    }
    return s;
}

/*
 * Candidate-list-restricted greedy NN + strict candidate 2-opt + double-bridge ILS.
 * Note: adj_nbr slices per vertex MUST be sorted ascending.
 * Lexicographically minimizes (non_cand_edges, tour_length) so candidate-only tours
 * are always preferred over tours containing fallback non-candidate edges.
 * Writes best tour length to *len_out and exact non-candidate edge count to *non_cand_out.
 */
int solve_candidate_ils_c(
    int n,
    int dim,
    const double *pts,
    const int32_t *adj_off,
    const int32_t *adj_nbr,
    int n_kicks,
    uint64_t seed,
    double *len_out,
    int *non_cand_out
) {
    if (n <= 3 || dim <= 0 || !pts || !adj_off || !adj_nbr || !len_out || !non_cand_out) return -1;

    int *tour = (int *)malloc((size_t)n * sizeof(int));
    int *best_tour = (int *)malloc((size_t)n * sizeof(int));
    int *cand_tour = (int *)malloc((size_t)n * sizeof(int));
    int *pos_of = (int *)malloc((size_t)n * sizeof(int));
    uint8_t *used = (uint8_t *)malloc((size_t)n * sizeof(uint8_t));
    if (!tour || !best_tour || !cand_tour || !pos_of || !used) {
        free(tour); free(best_tour); free(cand_tour); free(pos_of); free(used);
        return -1;
    }

    double best_len = DBL_MAX;
    int best_nc = n + 1;
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;

    int starts = (n < 5) ? n : 5;
    for (int s = 0; s < starts; s++) {
        int start = (s * (n / starts)) % n;
        memset(used, 0, (size_t)n);
        tour[0] = start;
        used[start] = 1;
        for (int pos = 1; pos < n; pos++) {
            int cur = tour[pos - 1];
            int best_j = -1;
            double best_d = DBL_MAX;
            for (int e = adj_off[cur]; e < adj_off[cur + 1]; e++) {
                int j = adj_nbr[e];
                if (!used[j]) {
                    double d = dist_nd(pts, dim, cur, j);
                    if (d < best_d) { best_d = d; best_j = j; }
                }
            }
            if (best_j == -1) {
                for (int j = 0; j < n; j++) {
                    if (!used[j]) {
                        double d = dist_nd(pts, dim, cur, j);
                        if (d < best_d) { best_d = d; best_j = j; }
                    }
                }
            }
            tour[pos] = best_j;
            used[best_j] = 1;
        }
        run_candidate_2opt(n, dim, pts, adj_off, adj_nbr, tour, pos_of);
        int cur_nc = count_non_cand_edges(n, adj_off, adj_nbr, tour);
        double cur_len = eval_tour_len(n, dim, pts, tour);
        if (cur_nc < best_nc || (cur_nc == best_nc && cur_len < best_len)) {
            best_nc = cur_nc;
            best_len = cur_len;
            memcpy(best_tour, tour, (size_t)n * sizeof(int));
        }
    }

    if (n >= 8) {
        for (int kick = 0; kick < n_kicks; kick++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            int p1 = 1 + (int)((rng * 0x2545F4914F6CDD1DULL >> 32) % (uint32_t)(n / 4));
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            int p2 = p1 + 1 + (int)((rng * 0x2545F4914F6CDD1DULL >> 32) % (uint32_t)(n / 4));
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            int p3 = p2 + 1 + (int)((rng * 0x2545F4914F6CDD1DULL >> 32) % (uint32_t)(n / 4));
            if (p3 >= n) p3 = n - 1;

            int m = 0;
            for (int i = 0; i < p1; i++) cand_tour[m++] = best_tour[i];
            for (int i = p3; i < n; i++) cand_tour[m++] = best_tour[i];
            for (int i = p2; i < p3; i++) cand_tour[m++] = best_tour[i];
            for (int i = p1; i < p2; i++) cand_tour[m++] = best_tour[i];

            run_candidate_2opt(n, dim, pts, adj_off, adj_nbr, cand_tour, pos_of);
            int cur_nc = count_non_cand_edges(n, adj_off, adj_nbr, cand_tour);
            double cur_len = eval_tour_len(n, dim, pts, cand_tour);
            if (cur_nc < best_nc || (cur_nc == best_nc && cur_len < best_len - 1e-9)) {
                best_nc = cur_nc;
                best_len = cur_len;
                memcpy(best_tour, cand_tour, (size_t)n * sizeof(int));
            }
        }
    }

    *len_out = best_len;
    *non_cand_out = best_nc;
    free(tour); free(best_tour); free(cand_tour); free(pos_of); free(used);
    return 0;
}

/* ---------------- Pure-C99 Sparse Held-Karp Ascent + Alpha-Nearness Top-k ---------------- */

typedef struct {
    double w;
    int32_t u;
    int32_t v;
} sp_edge_t;

static inline uint64_t dbl_key(double d) {
    uint64_t bits;
    memcpy(&bits, &d, sizeof(bits));
    uint64_t mask = (bits & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return bits ^ mask;
}

static void radix_sort_sp(sp_edge_t *arr, sp_edge_t *tmp, int m) {
    if (m <= 1) return;
    uint32_t counts[256];
    sp_edge_t *src = arr;
    sp_edge_t *dst = tmp;
    for (int pass = 0; pass < 8; pass++) {
        int shift = pass * 8;
        memset(counts, 0, sizeof(counts));
        for (int i = 0; i < m; i++) counts[(dbl_key(src[i].w) >> shift) & 0xFFu]++;
        uint32_t sum = 0;
        for (int b = 0; b < 256; b++) { uint32_t c = counts[b]; counts[b] = sum; sum += c; }
        for (int i = 0; i < m; i++) {
            uint32_t bkt = (dbl_key(src[i].w) >> shift) & 0xFFu;
            dst[counts[bkt]++] = src[i];
        }
        sp_edge_t *sw = src; src = dst; dst = sw;
    }
}

static inline int32_t sp_find_root(const int32_t *p, int32_t x) {
    while (p[x] != x) x = p[x];
    return x;
}

static inline int32_t sp_find_pc(int32_t *p, int32_t x) {
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
    return x;
}

static inline double sp_bottleneck(
    const int32_t *par,
    const int32_t *step,
    const double *lw,
    const int32_t *comp,
    int32_t u,
    int32_t v
) {
    if (u == v) return 0.0;
    if (comp[u] != comp[v]) return DBL_MAX;
    double res = -DBL_MAX;
    while (u != v) {
        if (step[u] < step[v]) {
            if (lw[u] > res) res = lw[u];
            u = par[u];
        } else {
            if (lw[v] > res) res = lw[v];
            v = par[v];
        }
    }
    return res;
}

/*
 * Pure-C99 Sparse Held-Karp 1-tree subgradient ascent + CompactDSUBottleneck + top-k
 * alpha-nearness selection per vertex (zero Python bottleneck).
 *
 * Inputs:
 *   - Undirected edge list (edge_u, edge_v, edge_w) of length m
 *   - Per-vertex pool_nbr[n * pool_k], pool_dist[n * pool_k]
 *   - k_out: number of lowest-alpha neighbors to select per vertex (k_out <= pool_k)
 * Output:
 *   - out_nbr[n * k_out]: selected top-k_out neighbor indices per vertex
 */
int hk_alpha_knn_sparse_c(
    int n,
    int m,
    const int32_t *edge_u,
    const int32_t *edge_v,
    const double *edge_w,
    int pool_k,
    const int32_t *pool_nbr,
    const double *pool_dist,
    int k_out,
    int max_iters,
    int32_t *out_nbr
) {
    if (n <= 3 || m <= 0 || pool_k <= 0 || k_out <= 0 || k_out > pool_k || !out_nbr) return -1;

    sp_edge_t *arr = (sp_edge_t *)malloc((size_t)m * sizeof(sp_edge_t));
    sp_edge_t *tmp = (sp_edge_t *)malloc((size_t)m * sizeof(sp_edge_t));
    double *pi = (double *)calloc((size_t)n, sizeof(double));
    double *best_pi = (double *)calloc((size_t)n, sizeof(double));
    int32_t *par = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *rnk = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *deg = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *step_arr = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    double *lw = (double *)malloc((size_t)n * sizeof(double));
    int32_t *comp = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *rmap = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    double *top_a = (double *)malloc((size_t)k_out * sizeof(double));
    int32_t *top_v = (int32_t *)malloc((size_t)k_out * sizeof(int32_t));

    if (!arr || !tmp || !pi || !best_pi || !par || !rnk || !deg ||
        !step_arr || !lw || !comp || !rmap || !top_a || !top_v) {
        free(arr); free(tmp); free(pi); free(best_pi); free(par); free(rnk); free(deg);
        free(step_arr); free(lw); free(comp); free(rmap); free(top_a); free(top_v);
        return -1;
    }

    double best_lb = -DBL_MAX;
    double step_size = 0.0;

    for (int it = 0; it < max_iters; it++) {
        int m_sub = 0;
        double z_w1 = DBL_MAX, z_w2 = DBL_MAX;
        int32_t z_v1 = -1, z_v2 = -1;

        for (int i = 0; i < m; i++) {
            int32_t u = edge_u[i], v = edge_v[i];
            double w = edge_w[i] + pi[u] + pi[v];
            if (u == 0 || v == 0) {
                int32_t other = (u == 0) ? v : u;
                if (w < z_w1) { z_w2 = z_w1; z_v2 = z_v1; z_w1 = w; z_v1 = other; }
                else if (w < z_w2) { z_w2 = w; z_v2 = other; }
            } else {
                arr[m_sub].w = w; arr[m_sub].u = u; arr[m_sub].v = v;
                m_sub++;
            }
        }
        radix_sort_sp(arr, tmp, m_sub);

        for (int i = 0; i < n; i++) { par[i] = i; rnk[i] = 0; deg[i] = 0; }
        double tree_w = 0.0;
        int taken = 0;
        for (int i = 0; i < m_sub && taken < n - 2; i++) {
            int32_t ru = sp_find_pc(par, arr[i].u);
            int32_t rv = sp_find_pc(par, arr[i].v);
            if (ru != rv) {
                if (rnk[ru] < rnk[rv]) { int32_t sw = ru; ru = rv; rv = sw; }
                par[rv] = ru;
                if (rnk[ru] == rnk[rv]) rnk[ru]++;
                deg[arr[i].u]++; deg[arr[i].v]++;
                tree_w += arr[i].w;
                taken++;
            }
        }
        if (z_v1 != -1) { tree_w += z_w1; deg[0]++; deg[z_v1]++; }
        if (z_v2 != -1) { tree_w += z_w2; deg[0]++; deg[z_v2]++; }

        double pi_sum = 0.0;
        for (int i = 0; i < n; i++) pi_sum += pi[i];
        double lb = tree_w - 2.0 * pi_sum;
        if (lb > best_lb) {
            best_lb = lb;
            memcpy(best_pi, pi, (size_t)n * sizeof(double));
        }

        if (it == 0) {
            step_size = (fabs(lb) / (double)n) * 0.5;
            if (step_size < 1e-6) step_size = 1.0;
        }
        int norm2 = 0;
        for (int i = 0; i < n; i++) { int d = deg[i] - 2; norm2 += d * d; }
        if (norm2 == 0) break;

        for (int i = 0; i < n; i++) pi[i] += step_size * (double)(deg[i] - 2);
        step_size *= 0.94;
    }

    /* Final uncompressed CompactDSUBottleneck on {1..n-1} using best_pi */
    int m_sub = 0;
    for (int i = 0; i < m; i++) {
        int32_t u = edge_u[i], v = edge_v[i];
        if (u != 0 && v != 0) {
            arr[m_sub].w = edge_w[i] + best_pi[u] + best_pi[v];
            arr[m_sub].u = u; arr[m_sub].v = v;
            m_sub++;
        }
    }
    radix_sort_sp(arr, tmp, m_sub);

    for (int i = 0; i < n; i++) {
        par[i] = i; rnk[i] = 0; step_arr[i] = 1000000000; lw[i] = DBL_MAX; rmap[i] = -1;
    }
    int st = 0;
    for (int i = 0; i < m_sub && st < n - 2; i++) {
        int32_t ru = sp_find_root(par, arr[i].u);
        int32_t rv = sp_find_root(par, arr[i].v);
        if (ru != rv) {
            st++;
            if (rnk[ru] < rnk[rv]) { int32_t sw = ru; ru = rv; rv = sw; }
            par[rv] = ru;
            lw[rv] = arr[i].w;
            step_arr[rv] = st;
            if (rnk[ru] == rnk[rv]) rnk[ru]++;
        }
    }
    int ncomps = 0;
    for (int i = 0; i < n; i++) {
        int32_t r = sp_find_root(par, i);
        if (rmap[r] == -1) rmap[r] = ncomps++;
        comp[i] = rmap[r];
    }

    /* Second cheapest edge from vertex 0 */
    double z1 = DBL_MAX, z2 = DBL_MAX;
    for (int r = 0; r < pool_k; r++) {
        int32_t v = pool_nbr[r];
        double w = pool_dist[r] + best_pi[0] + best_pi[v];
        if (w < z1) { z2 = z1; z1 = w; }
        else if (w < z2) { z2 = w; }
    }
    double sec_z = (z2 < DBL_MAX * 0.5) ? z2 : z1;

    /* Select top k_out lowest alpha-nearness neighbors per vertex */
    for (int u = 0; u < n; u++) {
        int filled = 0;
        const int32_t *rnbr = pool_nbr + (size_t)u * (size_t)pool_k;
        const double *rdist = pool_dist + (size_t)u * (size_t)pool_k;
        for (int r = 0; r < pool_k; r++) {
            int32_t v = rnbr[r];
            double w_pi = rdist[r] + best_pi[u] + best_pi[v];
            double bn = (u == 0 || v == 0) ? sec_z : sp_bottleneck(par, step_arr, lw, comp, u, v);
            double alpha = (w_pi > bn) ? (w_pi - bn) : 0.0;
            if (filled < k_out) {
                int pos = filled++;
                while (pos > 0 && top_a[pos - 1] > alpha) {
                    top_a[pos] = top_a[pos - 1];
                    top_v[pos] = top_v[pos - 1];
                    pos--;
                }
                top_a[pos] = alpha;
                top_v[pos] = v;
            } else if (alpha < top_a[k_out - 1]) {
                int pos = k_out - 1;
                while (pos > 0 && top_a[pos - 1] > alpha) {
                    top_a[pos] = top_a[pos - 1];
                    top_v[pos] = top_v[pos - 1];
                    pos--;
                }
                top_a[pos] = alpha;
                top_v[pos] = v;
            }
        }
        memcpy(out_nbr + (size_t)u * (size_t)k_out, top_v, (size_t)k_out * sizeof(int32_t));
    }

    free(arr); free(tmp); free(pi); free(best_pi); free(par); free(rnk); free(deg);
    free(step_arr); free(lw); free(comp); free(rmap); free(top_a); free(top_v);
    return 0;
}
