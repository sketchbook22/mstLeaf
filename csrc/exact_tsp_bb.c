/*
 * exact_tsp_bb.c — Fast C99 Exact Symmetric TSP Solver for High-Dimensional Point Clouds.
 *
 * Provides two 100% exact certified solvers on an n x n double distance matrix:
 *   1. solve_held_karp_c (n <= 20): Exact bitmask dynamic programming O(n^2 2^(n-1)).
 *   2. solve_onetree_bb_c (n <= 50): Exact Held-Karp 1-tree Lagrangian subgradient
 *      lower bound + multi-start 2-opt/Or-opt upper bound + depth-first Branch & Bound.
 *      Returns certified = 1 iff optimality is mathematically proven within max_nodes.
 *
 * Build:
 *   gcc -O3 -shared -fPIC -Wall -Wextra -o csrc/libexact_tsp.so csrc/exact_tsp_bb.c -lm
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- 1. Exact Held-Karp Bitmask DP (n <= 20) ---------------- */

int solve_held_karp_c(int n, const double *dmat, int *tour_out, double *len_out) {
    if (n <= 0 || n > 20) return -1;
    if (n <= 3) {
        double tot = 0.0;
        for (int i = 0; i < n; i++) {
            tour_out[i] = i;
            if (n >= 2) tot += dmat[i * n + ((i + 1) % n)];
        }
        *len_out = tot;
        return 1;
    }

    int m = n - 1;
    size_t full = (size_t)1 << m;
    double *dp = (double *)malloc(full * (size_t)m * sizeof(double));
    int8_t *par = (int8_t *)malloc(full * (size_t)m * sizeof(int8_t));
    if (!dp || !par) {
        free(dp);
        free(par);
        return -1;
    }

    for (size_t i = 0; i < full * (size_t)m; i++) {
        dp[i] = DBL_MAX * 0.25;
        par[i] = -1;
    }
    for (int i = 0; i < m; i++) {
        dp[((size_t)1 << i) * (size_t)m + (size_t)i] = dmat[0 * n + (i + 1)];
    }

    for (size_t mask = 1; mask < full; mask++) {
        for (int last = 0; last < m; last++) {
            if (!(mask & ((size_t)1 << last))) continue;
            double cur = dp[mask * (size_t)m + (size_t)last];
            if (cur >= DBL_MAX * 0.1) continue;
            size_t rem = (~mask) & (full - 1);
            const double *row = dmat + (last + 1) * n;
            while (rem) {
                int nxt = __builtin_ctzll(rem);
                size_t bit = (size_t)1 << nxt;
                rem ^= bit;
                size_t nmask = mask | bit;
                double ncost = cur + row[nxt + 1];
                size_t idx = nmask * (size_t)m + (size_t)nxt;
                if (ncost < dp[idx]) {
                    dp[idx] = ncost;
                    par[idx] = (int8_t)last;
                }
            }
        }
    }

    double best = DBL_MAX;
    int best_last = 0;
    size_t fmask = full - 1;
    for (int i = 0; i < m; i++) {
        double c = dp[fmask * (size_t)m + (size_t)i] + dmat[(i + 1) * n + 0];
        if (c < best) {
            best = c;
            best_last = i;
        }
    }

    tour_out[0] = 0;
    size_t mask = fmask;
    int cur = best_last;
    for (int pos = n - 1; pos >= 1; pos--) {
        tour_out[pos] = cur + 1;
        int prev = par[mask * (size_t)m + (size_t)cur];
        mask ^= ((size_t)1 << cur);
        cur = prev;
    }

    *len_out = best;
    free(dp);
    free(par);
    return 1;
}

/* ---------------- 2. Exact 1-Tree Branch-and-Bound (n <= 50) ---------------- */

#define MAXN 52
#define EDGE_FREE 0
#define EDGE_REQ  1
#define EDGE_FORB -1

typedef struct {
    int n;
    const double *dmat;
    int8_t state[MAXN][MAXN];
    int req_deg[MAXN];
    double best_ub;
    int best_tour[MAXN];
    long nodes_visited;
    long max_nodes;
    int aborted;
} bb_ctx;

static double tour_cost(int n, const double *dmat, const int *t) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        s += dmat[t[i] * n + t[(i + 1) % n]];
    }
    return s;
}

static void improve_tour_2opt_oropt(int n, const double *dmat, int *t) {
    int improved = 1;
    while (improved) {
        improved = 0;
        /* 2-opt */
        for (int i = 0; i < n - 1; i++) {
            for (int j = i + 2; j < n; j++) {
                if (i == 0 && j == n - 1) continue;
                int a = t[i], b = t[i + 1];
                int c = t[j], d = t[(j + 1) % n];
                double delta = (dmat[a * n + c] + dmat[b * n + d]) -
                               (dmat[a * n + b] + dmat[c * n + d]);
                if (delta < -1e-9) {
                    int l = i + 1, r = j;
                    while (l < r) {
                        int tmp = t[l];
                        t[l] = t[r];
                        t[r] = tmp;
                        l++;
                        r--;
                    }
                    improved = 1;
                }
            }
        }
        /* Or-opt (1-node, 2-node, 3-node segment relocation) */
        for (int seg = 1; seg <= 3; seg++) {
            if (n <= seg + 2) continue;
            for (int i = 0; i < n; i++) {
                int prev = t[(i - 1 + n) % n];
                int first = t[i];
                int last = t[(i + seg - 1) % n];
                int next = t[(i + seg) % n];
                double rem_gain = dmat[prev * n + first] + dmat[last * n + next] - dmat[prev * n + next];
                for (int j = 0; j < n; j++) {
                    /* Ensure insertion edge (t[j], t[j+1]) does not overlap removed segment */
                    int overlap = 0;
                    for (int k = -1; k < seg; k++) {
                        if (j == (i + k + n) % n) { overlap = 1; break; }
                    }
                    if (overlap) continue;
                    int u = t[j], v = t[(j + 1) % n];
                    /* Check both orientations for seg > 1 */
                    double add_fwd = dmat[u * n + first] + dmat[last * n + v] - dmat[u * n + v];
                    double add_rev = (seg > 1)
                        ? (dmat[u * n + last] + dmat[first * n + v] - dmat[u * n + v])
                        : DBL_MAX;
                    int rev = (seg > 1 && add_rev < add_fwd);
                    double best_add = rev ? add_rev : add_fwd;
                    if (best_add - rem_gain < -1e-9) {
                        int buf[MAXN], seg_nodes[3];
                        for (int k = 0; k < seg; k++) seg_nodes[k] = t[(i + k) % n];
                        uint8_t in_seg[MAXN] = {0};
                        for (int k = 0; k < seg; k++) in_seg[(i + k) % n] = 1;
                        int m = 0;
                        for (int idx = 0; idx < n; idx++) {
                            if (in_seg[idx]) continue;
                            buf[m++] = t[idx];
                            if (idx == j) {
                                if (rev) {
                                    for (int k = seg - 1; k >= 0; k--) buf[m++] = seg_nodes[k];
                                } else {
                                    for (int k = 0; k < seg; k++) buf[m++] = seg_nodes[k];
                                }
                            }
                        }
                        memcpy(t, buf, (size_t)n * sizeof(int));
                        improved = 1;
                        goto next_iter;
                    }
                }
            }
        }
    next_iter:;
    }
}

static void init_upper_bound(bb_ctx *ctx) {
    int n = ctx->n;
    int t[MAXN];
    uint8_t used[MAXN];
    ctx->best_ub = DBL_MAX;

    /* Nearest-neighbor from every start vertex + 2-opt/Or-opt + double-bridge kicks */
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int start = 0; start < n; start++) {
        memset(used, 0, sizeof(used));
        t[0] = start;
        used[start] = 1;
        for (int pos = 1; pos < n; pos++) {
            int cur = t[pos - 1];
            int best_j = -1;
            double best_d = DBL_MAX;
            for (int j = 0; j < n; j++) {
                if (!used[j] && ctx->dmat[cur * n + j] < best_d) {
                    best_d = ctx->dmat[cur * n + j];
                    best_j = j;
                }
            }
            t[pos] = best_j;
            used[best_j] = 1;
        }
        improve_tour_2opt_oropt(n, ctx->dmat, t);
        double c = tour_cost(n, ctx->dmat, t);
        if (c < ctx->best_ub) {
            ctx->best_ub = c;
            memcpy(ctx->best_tour, t, (size_t)n * sizeof(int));
        }
    }

    /* 30 random double-bridge ILS kicks from best tour */
    memcpy(t, ctx->best_tour, (size_t)n * sizeof(int));
    if (n >= 8) {
        for (int kick = 0; kick < 30; kick++) {
            int cur_t[MAXN];
            memcpy(cur_t, ctx->best_tour, (size_t)n * sizeof(int));
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            int p1 = 1 + (int)((rng * 0x2545F4914F6CDD1DULL >> 32) % (uint32_t)(n / 4));
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            int p2 = p1 + 1 + (int)((rng * 0x2545F4914F6CDD1DULL >> 32) % (uint32_t)(n / 4));
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            int p3 = p2 + 1 + (int)((rng * 0x2545F4914F6CDD1DULL >> 32) % (uint32_t)(n / 4));
            if (p3 >= n) p3 = n - 1;
            int nb[MAXN], m = 0;
            for (int i = 0; i < p1; i++) nb[m++] = cur_t[i];
            for (int i = p3; i < n; i++) nb[m++] = cur_t[i];
            for (int i = p2; i < p3; i++) nb[m++] = cur_t[i];
            for (int i = p1; i < p2; i++) nb[m++] = cur_t[i];
            improve_tour_2opt_oropt(n, ctx->dmat, nb);
            double c = tour_cost(n, ctx->dmat, nb);
            if (c < ctx->best_ub - 1e-9) {
                ctx->best_ub = c;
                memcpy(ctx->best_tour, nb, (size_t)n * sizeof(int));
            }
        }
    }
}

/*
 * Compute minimum 1-tree on vertex 0 with potentials pi[0..n-1] respecting
 * required (EDGE_REQ) and forbidden (EDGE_FORB) edges.
 * Returns 1 if valid 1-tree exists, 0 if infeasible.
 */
static int compute_1tree(
    const bb_ctx *ctx,
    const double *pi,
    double *lb_out,
    int *deg_out,
    int (*tree_edges)[2],
    int *num_te
) {
    int n = ctx->n;
    const double BIG_REQ = -1e12;
    memset(deg_out, 0, (size_t)n * sizeof(int));
    *num_te = 0;

    /* Prim's MST on vertices 1..n-1 */
    uint8_t in_mst[MAXN] = {0};
    double min_w[MAXN];
    int parent[MAXN];
    for (int i = 1; i < n; i++) {
        min_w[i] = DBL_MAX;
        parent[i] = -1;
    }
    in_mst[1] = 1;
    for (int j = 2; j < n; j++) {
        int8_t st = ctx->state[1][j];
        if (st != EDGE_FORB) {
            min_w[j] = (st == EDGE_REQ) ? BIG_REQ : (ctx->dmat[1 * n + j] + pi[1] + pi[j]);
            parent[j] = 1;
        }
    }

    double true_cost = 0.0;
    for (int step = 1; step < n - 1; step++) {
        int best_v = -1;
        double best_w = DBL_MAX;
        for (int j = 2; j < n; j++) {
            if (!in_mst[j] && min_w[j] < best_w) {
                best_w = min_w[j];
                best_v = j;
            }
        }
        if (best_v == -1) return 0; /* disconnected */
        in_mst[best_v] = 1;
        int u = parent[best_v];
        tree_edges[*num_te][0] = u;
        tree_edges[*num_te][1] = best_v;
        (*num_te)++;
        deg_out[u]++;
        deg_out[best_v]++;
        true_cost += ctx->dmat[u * n + best_v] + pi[u] + pi[best_v];

        for (int j = 2; j < n; j++) {
            if (in_mst[j]) continue;
            int8_t st = ctx->state[best_v][j];
            if (st == EDGE_FORB) continue;
            double w = (st == EDGE_REQ) ? BIG_REQ : (ctx->dmat[best_v * n + j] + pi[best_v] + pi[j]);
            if (w < min_w[j]) {
                min_w[j] = w;
                parent[j] = best_v;
            }
        }
    }

    /* Check all required edges inside 1..n-1 were included (if > n-2 required or cycle, infeasible) */
    for (int i = 1; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (ctx->state[i][j] == EDGE_REQ) {
                int found = 0;
                for (int k = 0; k < *num_te; k++) {
                    int a = tree_edges[k][0], b = tree_edges[k][1];
                    if ((a == i && b == j) || (a == j && b == i)) { found = 1; break; }
                }
                if (!found) return 0; /* required edges formed a subtour on 1..n-1! */
            }
        }
    }

    /* Add 2 cheapest valid edges incident to vertex 0 (prioritizing EDGE_REQ) */
    int b1 = -1, b2 = -1;
    double w1 = DBL_MAX, w2 = DBL_MAX;
    for (int j = 1; j < n; j++) {
        int8_t st = ctx->state[0][j];
        if (st == EDGE_FORB) continue;
        double w = (st == EDGE_REQ) ? (BIG_REQ + j * 1e-6) : (ctx->dmat[0 * n + j] + pi[0] + pi[j]);
        if (w < w1) {
            w2 = w1; b2 = b1;
            w1 = w;  b1 = j;
        } else if (w < w2) {
            w2 = w;  b2 = j;
        }
    }
    if (b1 == -1 || b2 == -1) return 0;

    tree_edges[*num_te][0] = 0; tree_edges[*num_te][1] = b1; (*num_te)++;
    tree_edges[*num_te][0] = 0; tree_edges[*num_te][1] = b2; (*num_te)++;
    deg_out[0] += 2;
    deg_out[b1]++;
    deg_out[b2]++;
    true_cost += (ctx->dmat[0 * n + b1] + pi[0] + pi[b1]) +
                 (ctx->dmat[0 * n + b2] + pi[0] + pi[b2]);

    double pi_sum = 0.0;
    for (int i = 0; i < n; i++) pi_sum += pi[i];
    *lb_out = true_cost - 2.0 * pi_sum;
    return 1;
}

static void extract_tour_from_2regular(int n, int (*te)[2], int *tour_out) {
    int adj[MAXN][2];
    int cnt[MAXN] = {0};
    for (int k = 0; k < n; k++) {
        int u = te[k][0], v = te[k][1];
        adj[u][cnt[u]++] = v;
        adj[v][cnt[v]++] = u;
    }
    tour_out[0] = 0;
    int prev = 0, cur = adj[0][0];
    for (int pos = 1; pos < n; pos++) {
        tour_out[pos] = cur;
        int nxt = (adj[cur][0] == prev) ? adj[cur][1] : adj[cur][0];
        prev = cur;
        cur = nxt;
    }
}

static int creates_premature_subtour(const bb_ctx *ctx, int u, int v) {
    if (ctx->req_deg[u] >= 2 || ctx->req_deg[v] >= 2) return 1;
    /* Walk required chain from v to see if it reaches u with length < n - 1 */
    int n = ctx->n;
    int len = 1;
    int prev = u, cur = v;
    while (1) {
        int nxt = -1;
        for (int w = 0; w < n; w++) {
            if (w != prev && ctx->state[cur][w] == EDGE_REQ) {
                nxt = w;
                break;
            }
        }
        if (nxt == -1) return 0;
        len++;
        if (nxt == u) {
            return (len < n) ? 1 : 0;
        }
        prev = cur;
        cur = nxt;
    }
}

static void bb_dfs(bb_ctx *ctx, const double *parent_pi, int iters) {
    if (ctx->aborted) return;
    ctx->nodes_visited++;
    if (ctx->nodes_visited > ctx->max_nodes) {
        ctx->aborted = 1;
        return;
    }

    int n = ctx->n;
    double pi[MAXN];
    memcpy(pi, parent_pi, (size_t)n * sizeof(double));

    double best_lb = -DBL_MAX;
    int best_deg[MAXN];
    int best_te[MAXN][2];
    int best_nte = 0;
    int cur_deg[MAXN];
    int cur_te[MAXN][2];
    int cur_nte = 0;

    double step_alpha = 1.5;
    for (int it = 0; it < iters; it++) {
        double lb = 0.0;
        if (!compute_1tree(ctx, pi, &lb, cur_deg, cur_te, &cur_nte)) {
            return; /* infeasible branch */
        }
        if (lb > best_lb) {
            best_lb = lb;
            memcpy(best_deg, cur_deg, (size_t)n * sizeof(int));
            memcpy(best_te, cur_te, sizeof(cur_te));
            best_nte = cur_nte;
        }
        if (best_lb >= ctx->best_ub - 1e-7) {
            return; /* pruned by upper bound! */
        }

        int norm2 = 0;
        for (int i = 0; i < n; i++) {
            int d = cur_deg[i] - 2;
            norm2 += d * d;
        }
        if (norm2 == 0) {
            /* 1-tree is a valid Hamiltonian tour! */
            if (lb < ctx->best_ub - 1e-9) {
                ctx->best_ub = lb;
                extract_tour_from_2regular(n, cur_te, ctx->best_tour);
            }
            return;
        }
        double gap = (ctx->best_ub < DBL_MAX * 0.1)
                         ? (ctx->best_ub - lb)
                         : (fabs(lb) * 0.1 + 1.0);
        if (gap < 0.0) gap = 1e-6;
        double step = step_alpha * gap / (double)norm2;
        for (int i = 0; i < n; i++) {
            pi[i] += step * (double)(cur_deg[i] - 2);
        }
        step_alpha *= 0.92;
    }

    /* Pick vertex v with deg > 2 (highest degree) and branch on its free incident 1-tree edges */
    int branch_v = -1, max_d = 2;
    for (int i = 0; i < n; i++) {
        if (best_deg[i] > max_d) {
            max_d = best_deg[i];
            branch_v = i;
        }
    }
    if (branch_v == -1) return;

    int cands[MAXN];
    int nc = 0;
    for (int k = 0; k < best_nte; k++) {
        int a = best_te[k][0], b = best_te[k][1];
        int other = (a == branch_v) ? b : ((b == branch_v) ? a : -1);
        if (other != -1 && ctx->state[branch_v][other] == EDGE_FREE) {
            cands[nc++] = other;
        }
    }
    if (nc == 0) return;

    /* Sort cands by descending edge length so we forbid long edges first or branch cleanly:
     * Standard Volgenant-Jonker / Held-Karp 3-way disjunction on e1 = (v, cands[0]), e2 = (v, cands[1]):
     *   Branch 1: forbid e1
     *   Branch 2: require e1, forbid e2
     *   Branch 3: require e1 and require e2 (if valid)
     * Or simpler binary branch on longest free 1-tree edge incident to branch_v:
     *   Left: forbid (branch_v, u)  [tightens 1-tree immediately]
     *   Right: require (branch_v, u) [if no premature subtour]
     */
    int best_u = cands[0];
    double max_len = -1.0;
    for (int i = 0; i < nc; i++) {
        double d = ctx->dmat[branch_v * n + cands[i]];
        if (d > max_len) {
            max_len = d;
            best_u = cands[i];
        }
    }

    /* Branch A: Forbid (branch_v, best_u) */
    ctx->state[branch_v][best_u] = ctx->state[best_u][branch_v] = EDGE_FORB;
    bb_dfs(ctx, pi, 18);
    ctx->state[branch_v][best_u] = ctx->state[best_u][branch_v] = EDGE_FREE;

    if (ctx->aborted) return;

    /* Branch B: Require (branch_v, best_u) if feasible */
    if (!creates_premature_subtour(ctx, branch_v, best_u)) {
        ctx->state[branch_v][best_u] = ctx->state[best_u][branch_v] = EDGE_REQ;
        ctx->req_deg[branch_v]++;
        ctx->req_deg[best_u]++;

        /* Auto-forbid other free edges if req_deg hits 2 */
        int saved_forb[2][MAXN];
        int n_saved[2] = {0, 0};
        int endpoints[2] = {branch_v, best_u};
        for (int ep = 0; ep < 2; ep++) {
            int w0 = endpoints[ep];
            if (ctx->req_deg[w0] == 2) {
                for (int j = 0; j < n; j++) {
                    if (j != w0 && ctx->state[w0][j] == EDGE_FREE) {
                        ctx->state[w0][j] = ctx->state[j][w0] = EDGE_FORB;
                        saved_forb[ep][n_saved[ep]++] = j;
                    }
                }
            }
        }

        bb_dfs(ctx, pi, 18);

        for (int ep = 0; ep < 2; ep++) {
            int w0 = endpoints[ep];
            for (int k = 0; k < n_saved[ep]; k++) {
                int j = saved_forb[ep][k];
                ctx->state[w0][j] = ctx->state[j][w0] = EDGE_FREE;
            }
        }
        ctx->req_deg[branch_v]--;
        ctx->req_deg[best_u]--;
        ctx->state[branch_v][best_u] = ctx->state[best_u][branch_v] = EDGE_FREE;
    }
}

int solve_onetree_bb_direct_c(
    int n,
    const double *dmat,
    long max_nodes,
    int *tour_out,
    double *len_out,
    long *nodes_out
) {
    if (n <= 0 || n > 50) return -1;
    if (n <= 3) {
        *nodes_out = 1;
        return solve_held_karp_c(n, dmat, tour_out, len_out);
    }

    bb_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n = n;
    ctx.dmat = dmat;
    ctx.max_nodes = (max_nodes > 0) ? max_nodes : 200000L;

    init_upper_bound(&ctx);

    double root_pi[MAXN] = {0.0};
    bb_dfs(&ctx, root_pi, 80);

    memcpy(tour_out, ctx.best_tour, (size_t)n * sizeof(int));
    *len_out = ctx.best_ub;
    *nodes_out = ctx.nodes_visited;
    return ctx.aborted ? 0 : 1; /* 1 = mathematically certified optimal! */
}

int solve_onetree_bb_c(
    int n,
    const double *dmat,
    long max_nodes,
    int *tour_out,
    double *len_out,
    long *nodes_out
) {
    if (n <= 0 || n > 50) return -1;
    if (n <= 18) {
        *nodes_out = 1;
        return solve_held_karp_c(n, dmat, tour_out, len_out);
    }
    return solve_onetree_bb_direct_c(n, dmat, max_nodes, tour_out, len_out, nodes_out);
}

static void improve_restricted_2opt(int n, const double *dmat, const uint8_t *allowed, int *t) {
    int improved = 1;
    while (improved) {
        improved = 0;
        for (int i = 0; i < n - 1; i++) {
            for (int j = i + 2; j < n; j++) {
                if (i == 0 && j == n - 1) continue;
                int a = t[i], b = t[i + 1];
                int c = t[j], d = t[(j + 1) % n];
                if (!allowed[a * n + c] || !allowed[b * n + d]) continue;
                double delta = (dmat[a * n + c] + dmat[b * n + d]) -
                               (dmat[a * n + b] + dmat[c * n + d]);
                if (delta < -1e-9) {
                    int l = i + 1, r = j;
                    while (l < r) {
                        int tmp = t[l]; t[l] = t[r]; t[r] = tmp;
                        l++; r--;
                    }
                    improved = 1;
                }
            }
        }
    }
}

static void init_restricted_upper_bound(bb_ctx *ctx, const uint8_t *allowed) {
    int n = ctx->n;
    int t[MAXN];
    uint8_t used[MAXN];
    ctx->best_ub = DBL_MAX;

    /* Pass 1: Warnsdorff-rule (min remaining degree, tie-break by distance) + NN from every start */
    for (int mode = 0; mode < 2; mode++) {
        for (int start = 0; start < n; start++) {
            memset(used, 0, sizeof(used));
            t[0] = start;
            used[start] = 1;
            int ok = 1;
            for (int pos = 1; pos < n; pos++) {
                int cur = t[pos - 1];
                int best_j = -1;
                int best_deg = 1000000;
                double best_d = DBL_MAX;
                for (int j = 0; j < n; j++) {
                    if (!used[j] && allowed[cur * n + j]) {
                        double d = ctx->dmat[cur * n + j];
                        if (mode == 0) {
                            int rdeg = 0;
                            for (int w = 0; w < n; w++) {
                                if (!used[w] && allowed[j * n + w]) rdeg++;
                            }
                            if (rdeg < best_deg || (rdeg == best_deg && d < best_d)) {
                                best_deg = rdeg;
                                best_d = d;
                                best_j = j;
                            }
                        } else {
                            if (d < best_d) {
                                best_d = d;
                                best_j = j;
                            }
                        }
                    }
                }
                if (best_j == -1) {
                    ok = 0;
                    break;
                }
                t[pos] = best_j;
                used[best_j] = 1;
            }
            if (ok && allowed[t[n - 1] * n + t[0]]) {
                improve_restricted_2opt(n, ctx->dmat, allowed, t);
                double c = tour_cost(n, ctx->dmat, t);
                if (c < ctx->best_ub) {
                    ctx->best_ub = c;
                    memcpy(ctx->best_tour, t, (size_t)n * sizeof(int));
                }
            }
        }
    }

    /* Pass 2: Randomized Warnsdorff restarts if still no tour found */
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int trial = 0; trial < 40 && ctx->best_ub >= DBL_MAX * 0.5; trial++) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        int start = (int)((rng * 0x2545F4914F6CDD1DULL >> 32) % (uint32_t)n);
        memset(used, 0, sizeof(used));
        t[0] = start;
        used[start] = 1;
        int ok = 1;
        for (int pos = 1; pos < n; pos++) {
            int cur = t[pos - 1];
            int cands[MAXN], cdeg[MAXN], nc = 0, min_d = 1000000;
            for (int j = 0; j < n; j++) {
                if (!used[j] && allowed[cur * n + j]) {
                    int rdeg = 0;
                    for (int w = 0; w < n; w++) {
                        if (!used[w] && allowed[j * n + w]) rdeg++;
                    }
                    cands[nc] = j;
                    cdeg[nc] = rdeg;
                    if (rdeg < min_d) min_d = rdeg;
                    nc++;
                }
            }
            if (nc == 0) { ok = 0; break; }
            int pool_c[MAXN], np = 0;
            for (int i = 0; i < nc; i++) {
                if (cdeg[i] <= min_d + 1) pool_c[np++] = cands[i];
            }
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            int pick = pool_c[(rng * 0x2545F4914F6CDD1DULL >> 32) % (uint32_t)np];
            t[pos] = pick;
            used[pick] = 1;
        }
        if (ok && allowed[t[n - 1] * n + t[0]]) {
            improve_restricted_2opt(n, ctx->dmat, allowed, t);
            double c = tour_cost(n, ctx->dmat, t);
            if (c < ctx->best_ub) {
                ctx->best_ub = c;
                memcpy(ctx->best_tour, t, (size_t)n * sizeof(int));
            }
        }
    }
}

/*
 * Exact 1-tree Branch-and-Bound restricted to candidate edges where allowed_mat[i*n + j] != 0.
 * Returns:
 *    1 = certified optimal tour within candidate graph
 *    2 = proven infeasible (no Hamiltonian tour exists in candidate graph)
 *    0 = node limit reached without full certification
 *   -1 = invalid arguments
 */
int solve_onetree_bb_restricted_c(
    int n,
    const double *dmat,
    const uint8_t *allowed_mat,
    long max_nodes,
    int *tour_out,
    double *len_out,
    long *nodes_out
) {
    if (n <= 3 || n > 50 || !dmat || !allowed_mat || !tour_out || !len_out || !nodes_out) {
        return -1;
    }

    bb_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n = n;
    ctx.dmat = dmat;
    ctx.max_nodes = (max_nodes > 0) ? max_nodes : 200000L;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i != j && !allowed_mat[i * n + j]) {
                ctx.state[i][j] = EDGE_FORB;
            }
        }
    }

    init_restricted_upper_bound(&ctx, allowed_mat);

    double root_pi[MAXN] = {0.0};
    bb_dfs(&ctx, root_pi, 80);

    *nodes_out = ctx.nodes_visited;
    if (ctx.best_ub >= DBL_MAX * 0.5) {
        *len_out = -1.0;
        return ctx.aborted ? 0 : 2; /* 2 = proven infeasible */
    }
    memcpy(tour_out, ctx.best_tour, (size_t)n * sizeof(int));
    *len_out = ctx.best_ub;
    return ctx.aborted ? 0 : 1;
}

/*
 * Held-Karp 1-tree Lagrangian subgradient ascent on full dmat (n <= 50).
 * Outputs converged potentials pi_out[0..n-1] and best lower bound *lb_out.
 * Returns 1 on success, -1 on invalid arguments.
 */
int compute_hk_ascent_c(
    int n,
    const double *dmat,
    int max_iters,
    double *pi_out,
    double *lb_out
) {
    if (n <= 3 || n > 50 || !dmat || !pi_out || !lb_out) return -1;
    bb_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n = n;
    ctx.dmat = dmat;
    init_upper_bound(&ctx);

    double pi[MAXN] = {0.0};
    double best_pi[MAXN] = {0.0};
    double best_lb = -DBL_MAX;
    int cur_deg[MAXN];
    int cur_te[MAXN][2];
    int cur_nte = 0;

    double step_alpha = 1.5;
    int iters = (max_iters > 0) ? max_iters : 100;
    for (int it = 0; it < iters; it++) {
        double lb = 0.0;
        if (!compute_1tree(&ctx, pi, &lb, cur_deg, cur_te, &cur_nte)) break;
        if (lb > best_lb) {
            best_lb = lb;
            memcpy(best_pi, pi, (size_t)n * sizeof(double));
        }
        int norm2 = 0;
        for (int i = 0; i < n; i++) {
            int d = cur_deg[i] - 2;
            norm2 += d * d;
        }
        if (norm2 == 0) break;
        double gap = ctx.best_ub - lb;
        if (gap <= 1e-9) break;
        double step = step_alpha * gap / (double)norm2;
        for (int i = 0; i < n; i++) {
            pi[i] += step * (double)(cur_deg[i] - 2);
        }
        step_alpha *= 0.94;
    }

    memcpy(pi_out, best_pi, (size_t)n * sizeof(double));
    *lb_out = best_lb;
    return 1;
}
