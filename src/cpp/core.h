#pragma once

#include <cstdint>

#if defined(_WIN32)
  #define KEP_API extern "C" __declspec(dllexport)
#else
  #define KEP_API extern "C" __attribute__((visibility("default")))
#endif

// Enumerate all canonical elementary directed cycles of length 2..max_k in a CSR graph.
// Output buffers:
//   out_verts: flat vertex IDs of length <= max_cycles * max_k
//   out_lens:  length of each cycle (2..max_k)
//   out_det_w: deterministic sum of edge weights
//   out_exp_w: failure-aware expected weight (all edges must succeed; optional 2-cycle fallback)
// Returns number of cycles found (up to max_cycles), or < 0 on error.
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
);

// Enumerate simple altruistic NDD chains of edge length 1..max_len starting from altruistic nodes.
// Each chain stores (len + 1) vertices in stride (max_len + 1) inside out_verts.
// Expected weight uses exact sequential truncation: sum_{m=1..L} (prod_{r=1..m} p_r) * w_m.
// Returns number of chains found (up to max_chains), or < 0 on error.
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
);

// Exact Branch-and-Bound Weighted Set-Packing solver for vertex-disjoint cycles/chains.
// Each candidate i in [0..n_items-1] has item_len[i] vertices stored at item_verts[i*stride ..].
// Outputs binary selection out_sel[0..n_items-1] and optimal value *out_opt_val.
// Stops early with best incumbent if node_limit > 0 is exceeded (sets *out_optimal = 0).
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
);

// Fast Monte Carlo CRN execution evaluator for a selected clearing plan (cycles + chains).
// Simulates independent edge crossmatch successes (Bernoulli edge_p) across n_sims trials.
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
);
