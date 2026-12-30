#include "core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

inline int32_t find_edge(
    int32_t u,
    int32_t v,
    const int32_t* row_ptr,
    const int32_t* col_idx
) {
    const int32_t start = row_ptr[u];
    const int32_t end = row_ptr[u + 1];
    for (int32_t e = start; e < end; ++e) {
        if (col_idx[e] == v) return e;
    }
    return -1;
}

} // namespace

KEP_API int32_t kep_enumerate_cycles(
    int32_t n_nodes,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const double* edge_w,
    const double* edge_p,
    const int32_t* is_altruistic,
    int32_t max_k,
    int32_t max_cycles,
    int32_t* out_verts,
    int32_t* out_lens,
    double* out_det_w,
    double* out_exp_w
) {
    if (n_nodes <= 0 || !row_ptr || !col_idx || !edge_w || !edge_p || !is_altruistic) return -1;
    if (max_k < 2 || max_k > 4 || max_cycles <= 0) return -2;

    int32_t count = 0;
    std::vector<int32_t> path(static_cast<std::size_t>(max_k));
    std::vector<int32_t> edges(static_cast<std::size_t>(max_k));
    std::vector<uint8_t> in_path(static_cast<std::size_t>(n_nodes), 0);

    auto emit = [&](int32_t len, int32_t close_e) {
        if (count >= max_cycles) return;
        double dw = edge_w[close_e];
        double prob = edge_p[close_e];
        for (int32_t i = 0; i < len - 1; ++i) {
            dw += edge_w[edges[i]];
            prob *= edge_p[edges[i]];
        }
        const std::size_t base = static_cast<std::size_t>(count) * static_cast<std::size_t>(max_k);
        for (int32_t i = 0; i < len; ++i) out_verts[base + i] = path[i];
        for (int32_t i = len; i < max_k; ++i) out_verts[base + i] = -1;
        out_lens[count] = len;
        out_det_w[count] = dw;
        out_exp_w[count] = prob * dw;
        ++count;
    };

    for (int32_t s = 0; s < n_nodes && count < max_cycles; ++s) {
        if (is_altruistic[s]) continue;
        path[0] = s;
        in_path[s] = 1;

        for (int32_t e1 = row_ptr[s]; e1 < row_ptr[s + 1] && count < max_cycles; ++e1) {
            const int32_t v1 = col_idx[e1];
            if (v1 <= s || is_altruistic[v1]) continue;
            path[1] = v1;
            edges[0] = e1;
            in_path[v1] = 1;

            // Check 2-cycle v1 -> s
            const int32_t e_close2 = find_edge(v1, s, row_ptr, col_idx);
            if (e_close2 >= 0) {
                emit(2, e_close2);
            }

            if (max_k >= 3 && count < max_cycles) {
                for (int32_t e2 = row_ptr[v1]; e2 < row_ptr[v1 + 1] && count < max_cycles; ++e2) {
                    const int32_t v2 = col_idx[e2];
                    if (v2 <= s || in_path[v2] || is_altruistic[v2]) continue;
                    path[2] = v2;
                    edges[1] = e2;
                    in_path[v2] = 1;

                    const int32_t e_close3 = find_edge(v2, s, row_ptr, col_idx);
                    if (e_close3 >= 0) {
                        emit(3, e_close3);
                    }

                    if (max_k >= 4 && count < max_cycles) {
                        for (int32_t e3 = row_ptr[v2]; e3 < row_ptr[v2 + 1] && count < max_cycles; ++e3) {
                            const int32_t v3 = col_idx[e3];
                            if (v3 <= s || in_path[v3] || is_altruistic[v3]) continue;
                            const int32_t e_close4 = find_edge(v3, s, row_ptr, col_idx);
                            if (e_close4 >= 0) {
                                path[3] = v3;
                                edges[2] = e3;
                                emit(4, e_close4);
                            }
                        }
                    }
                    in_path[v2] = 0;
                }
            }
            in_path[v1] = 0;
        }
        in_path[s] = 0;
    }
    return count;
}

KEP_API int32_t kep_enumerate_chains(
    int32_t n_nodes,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const double* edge_w,
    const double* edge_p,
    const int32_t* is_altruistic,
    int32_t max_len,
    int32_t max_chains,
    int32_t* out_verts,
    int32_t* out_lens,
    double* out_det_w,
    double* out_exp_w
) {
    if (n_nodes <= 0 || !row_ptr || !col_idx || !edge_w || !edge_p || !is_altruistic) return -1;
    if (max_len < 1 || max_chains <= 0) return -2;

    const int32_t stride = max_len + 1;
    int32_t count = 0;
    std::vector<int32_t> path(static_cast<std::size_t>(stride));
    std::vector<uint8_t> visited(static_cast<std::size_t>(n_nodes), 0);

    auto dfs = [&](auto&& self, int32_t u, int32_t depth, double det_acc, double exp_acc, double prod_p) -> void {
        if (count >= max_chains || depth >= max_len) return;
        for (int32_t e = row_ptr[u]; e < row_ptr[u + 1] && count < max_chains; ++e) {
            const int32_t v = col_idx[e];
            if (visited[v] || is_altruistic[v]) continue;
            const int32_t nd = depth + 1;
            const double new_det = det_acc + edge_w[e];
            const double new_prod = prod_p * edge_p[e];
            const double new_exp = exp_acc + new_prod * edge_w[e];

            path[nd] = v;
            visited[v] = 1;

            // Emit chain of edge-length nd (nd + 1 vertices)
            const std::size_t base = static_cast<std::size_t>(count) * static_cast<std::size_t>(stride);
            for (int32_t i = 0; i <= nd; ++i) out_verts[base + i] = path[i];
            for (int32_t i = nd + 1; i < stride; ++i) out_verts[base + i] = -1;
            out_lens[count] = nd;
            out_det_w[count] = new_det;
            out_exp_w[count] = new_exp;
            ++count;

            if (nd < max_len && count < max_chains) {
                self(self, v, nd, new_det, new_exp, new_prod);
            }
            visited[v] = 0;
        }
    };

    for (int32_t a = 0; a < n_nodes && count < max_chains; ++a) {
        if (!is_altruistic[a]) continue;
        path[0] = a;
        visited[a] = 1;
        dfs(dfs, a, 0, 0.0, 0.0, 1.0);
        visited[a] = 0;
    }
    return count;
}

KEP_API int32_t kep_solve_bnb_packing(
    int32_t n_nodes,
    int32_t n_items,
    int32_t stride,
    const int32_t* item_verts,
    const int32_t* item_lens,
    const double* item_vals,
    int64_t node_limit,
    int32_t* out_sel,
    double* out_opt_val,
    int32_t* out_optimal,
    int64_t* out_nodes_visited
) {
    if (n_nodes <= 0 || n_items < 0 || !out_sel || !out_opt_val || !out_optimal || !out_nodes_visited) return -1;
    for (int32_t i = 0; i < n_items; ++i) out_sel[i] = 0;
    if (n_items == 0) {
        *out_opt_val = 0.0;
        *out_optimal = 1;
        *out_nodes_visited = 0;
        return 0;
    }

    // Order items by descending value / length density for tight early incumbents & upper bounds.
    std::vector<int32_t> order(static_cast<std::size_t>(n_items));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const double da = item_vals[a] / std::max(1, item_lens[a]);
        const double db = item_vals[b] / std::max(1, item_lens[b]);
        if (da != db) return da > db;
        return item_vals[a] > item_vals[b];
    });

    // Precompute sorted per-item vertex lists and suffix max density
    std::vector<std::vector<int32_t>> verts(static_cast<std::size_t>(n_items));
    std::vector<double> vals(static_cast<std::size_t>(n_items));
    std::vector<double> dens(static_cast<std::size_t>(n_items));
    for (int32_t idx = 0; idx < n_items; ++idx) {
        const int32_t orig = order[idx];
        const int32_t len = item_lens[orig];
        verts[idx].resize(static_cast<std::size_t>(len));
        const std::size_t base = static_cast<std::size_t>(orig) * static_cast<std::size_t>(stride);
        for (int32_t j = 0; j < len; ++j) verts[idx][j] = item_verts[base + j];
        vals[idx] = item_vals[orig];
        dens[idx] = vals[idx] / std::max(1, len);
    }

    // Greedy warm start
    std::vector<uint8_t> used(static_cast<std::size_t>(n_nodes), 0);
    std::vector<uint8_t> cur_sel(static_cast<std::size_t>(n_items), 0);
    std::vector<uint8_t> best_sel(static_cast<std::size_t>(n_items), 0);
    double best_val = 0.0;
    for (int32_t i = 0; i < n_items; ++i) {
        if (vals[i] <= 0.0) continue;
        bool ok = true;
        for (int32_t v : verts[i]) {
            if (used[v]) { ok = false; break; }
        }
        if (ok) {
            for (int32_t v : verts[i]) used[v] = 1;
            best_sel[i] = 1;
            best_val += vals[i];
        }
    }
    std::fill(used.begin(), used.end(), 0);

    // Precompute per-vertex best remaining value-per-vertex density from index i onward?
    // Tighter fast upper bound: sum of remaining free nodes * dens[i] (since items sorted by density!),
    // tightened by summing only vertices that appear in at least one item j >= i.
    std::vector<int32_t> last_occ(static_cast<std::size_t>(n_nodes), -1);
    for (int32_t i = 0; i < n_items; ++i) {
        for (int32_t v : verts[i]) last_occ[v] = i;
    }

    int64_t visited_nodes = 0;
    bool hit_limit = false;

    auto bnb = [&](auto&& self, int32_t idx, double cur_val, int32_t free_nodes) -> void {
        if (hit_limit) return;
        if (node_limit > 0 && visited_nodes >= node_limit) {
            hit_limit = true;
            return;
        }
        ++visited_nodes;

        if (cur_val > best_val + 1e-12) {
            best_val = cur_val;
            best_sel = cur_sel;
        }
        if (idx >= n_items || free_nodes <= 0) return;

        // Upper bound 1: remaining free active nodes * max remaining density
        double ub_dens = cur_val + static_cast<double>(free_nodes) * dens[idx];
        if (ub_dens <= best_val + 1e-10) return;

        // Upper bound 2: exact vertex-fractional cap on feasible items >= idx
        // (accumulate each feasible item's value capped by remaining free capacity)
        double ub_feas = cur_val;
        int32_t active_free = 0;
        for (int32_t v = 0; v < n_nodes; ++v) {
            if (!used[v] && last_occ[v] >= idx) ++active_free;
        }
        if (cur_val + static_cast<double>(active_free) * dens[idx] <= best_val + 1e-10) return;
        for (int32_t j = idx; j < n_items; ++j) {
            bool ok = true;
            for (int32_t v : verts[j]) {
                if (used[v]) { ok = false; break; }
            }
            if (ok) ub_feas += vals[j];
            if (ub_feas > best_val + 1e-10) break;
        }
        if (ub_feas <= best_val + 1e-10) return;

        // Branch 1: Include item idx if vertex-disjoint
        bool can_take = (vals[idx] > 0.0);
        if (can_take) {
            for (int32_t v : verts[idx]) {
                if (used[v]) { can_take = false; break; }
            }
        }
        if (can_take) {
            for (int32_t v : verts[idx]) used[v] = 1;
            cur_sel[idx] = 1;
            self(self, idx + 1, cur_val + vals[idx], free_nodes - static_cast<int32_t>(verts[idx].size()));
            cur_sel[idx] = 0;
            for (int32_t v : verts[idx]) used[v] = 0;
        }

        // Branch 2: Exclude item idx
        self(self, idx + 1, cur_val, free_nodes);
    };

    bnb(bnb, 0, 0.0, n_nodes);

    for (int32_t i = 0; i < n_items; ++i) {
        if (best_sel[i]) out_sel[order[i]] = 1;
    }
    *out_opt_val = best_val;
    *out_optimal = hit_limit ? 0 : 1;
    *out_nodes_visited = visited_nodes;
    return 0;
}

KEP_API int32_t kep_simulate_execution(
    int32_t n_nodes,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const double* edge_p,
    const int32_t* is_high_pra,
    int32_t n_cycles,
    int32_t cyc_stride,
    const int32_t* cyc_verts,
    const int32_t* cyc_lens,
    int32_t n_chains,
    int32_t ch_stride,
    const int32_t* ch_verts,
    const int32_t* ch_lens,
    int32_t n_sims,
    uint64_t seed,
    double* out_mean_tx,
    double* out_mean_high_pra_tx,
    double* out_shatter_rate,
    double* out_mean_chain_depth
) {
    if (n_nodes <= 0 || n_sims <= 0 || !row_ptr || !col_idx || !edge_p || !is_high_pra) return -1;

    // Pre-resolve edge indices for selected cycles and chains
    std::vector<std::vector<int32_t>> cyc_edges(static_cast<std::size_t>(n_cycles));
    std::vector<int32_t> cyc_hpra(static_cast<std::size_t>(n_cycles), 0);
    for (int32_t c = 0; c < n_cycles; ++c) {
        const int32_t len = cyc_lens[c];
        cyc_edges[c].resize(static_cast<std::size_t>(len));
        const std::size_t base = static_cast<std::size_t>(c) * static_cast<std::size_t>(cyc_stride);
        for (int32_t i = 0; i < len; ++i) {
            const int32_t u = cyc_verts[base + i];
            const int32_t v = cyc_verts[base + ((i + 1) % len)];
            cyc_edges[c][i] = find_edge(u, v, row_ptr, col_idx);
            if (is_high_pra[v]) ++cyc_hpra[c];
        }
    }

    std::vector<std::vector<int32_t>> ch_edges(static_cast<std::size_t>(n_chains));
    std::vector<std::vector<int32_t>> ch_recips(static_cast<std::size_t>(n_chains));
    for (int32_t ch = 0; ch < n_chains; ++ch) {
        const int32_t len = ch_lens[ch];
        ch_edges[ch].resize(static_cast<std::size_t>(len));
        ch_recips[ch].resize(static_cast<std::size_t>(len));
        const std::size_t base = static_cast<std::size_t>(ch) * static_cast<std::size_t>(ch_stride);
        for (int32_t i = 0; i < len; ++i) {
            const int32_t u = ch_verts[base + i];
            const int32_t v = ch_verts[base + i + 1];
            ch_edges[ch][i] = find_edge(u, v, row_ptr, col_idx);
            ch_recips[ch][i] = v;
        }
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    double tot_tx = 0.0;
    double tot_hpra = 0.0;
    double tot_shattered = 0.0;
    double tot_depth = 0.0;

    for (int32_t s = 0; s < n_sims; ++s) {
        int32_t tx = 0;
        int32_t hpra = 0;
        int32_t shat = 0;
        for (int32_t c = 0; c < n_cycles; ++c) {
            bool ok = true;
            for (int32_t e : cyc_edges[c]) {
                if (e < 0 || u01(rng) > edge_p[e]) { ok = false; break; }
            }
            if (ok) {
                tx += cyc_lens[c];
                hpra += cyc_hpra[c];
            } else {
                ++shat;
            }
        }
        int32_t depth_sum = 0;
        for (int32_t ch = 0; ch < n_chains; ++ch) {
            int32_t d = 0;
            for (std::size_t i = 0; i < ch_edges[ch].size(); ++i) {
                const int32_t e = ch_edges[ch][i];
                if (e >= 0 && u01(rng) <= edge_p[e]) {
                    ++d;
                    ++tx;
                    if (is_high_pra[ch_recips[ch][i]]) ++hpra;
                } else {
                    break;
                }
            }
            depth_sum += d;
        }
        tot_tx += static_cast<double>(tx);
        tot_hpra += static_cast<double>(hpra);
        if (n_cycles > 0) tot_shattered += static_cast<double>(shat) / static_cast<double>(n_cycles);
        if (n_chains > 0) tot_depth += static_cast<double>(depth_sum) / static_cast<double>(n_chains);
    }

    const double inv = 1.0 / static_cast<double>(n_sims);
    *out_mean_tx = tot_tx * inv;
    *out_mean_high_pra_tx = tot_hpra * inv;
    *out_shatter_rate = tot_shattered * inv;
    *out_mean_chain_depth = tot_depth * inv;
    return 0;
}
