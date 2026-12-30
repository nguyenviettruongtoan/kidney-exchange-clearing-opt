"""Exact Kidney Exchange Clearinghouse Solver (C++17 BnB & SciPy HiGHS ILP)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from . import backend
from .pool import ExchangePool


@dataclass
class ClearingPlan:
    cyc_verts: np.ndarray       # (n_sel_c, max_k)
    cyc_lens: np.ndarray        # (n_sel_c,)
    ch_verts: np.ndarray        # (n_sel_ch, max_len + 1)
    ch_lens: np.ndarray         # (n_sel_ch,)
    objective_val: float
    planned_tx: int
    planned_high_pra_tx: int
    expected_true_tx: float
    expected_true_high_pra_tx: float
    expected_shatter_rate: float
    n_candidates: int
    solver_used: str


def _compute_true_plan_expectations(
    pool: ExchangePool,
    cyc_verts: np.ndarray,
    cyc_lens: np.ndarray,
    ch_verts: np.ndarray,
    ch_lens: np.ndarray,
) -> tuple[float, float, float, int, int]:
    """Exact closed-form expected realized transplants under true edge_p (no MC noise!)."""
    adj_p = [{} for _ in range(pool.n_nodes)]
    for u in range(pool.n_nodes):
        for e in range(int(pool.row_ptr[u]), int(pool.row_ptr[u + 1])):
            adj_p[u][int(pool.col_idx[e])] = float(pool.edge_p[e])

    exp_tx = 0.0
    exp_hp = 0.0
    shat_sum = 0.0
    plan_tx = 0
    plan_hp = 0

    for c in range(cyc_lens.size):
        k = int(cyc_lens[c])
        prod_p = 1.0
        hp = 0
        for i in range(k):
            u = int(cyc_verts[c, i])
            v = int(cyc_verts[c, (i + 1) % k])
            prod_p *= adj_p[u].get(v, 0.0)
            if pool.is_high_pra[v]:
                hp += 1
        plan_tx += k
        plan_hp += hp
        exp_tx += prod_p * k
        exp_hp += prod_p * hp
        shat_sum += (1.0 - prod_p)

    for ch in range(ch_lens.size):
        k = int(ch_lens[ch])
        prod_p = 1.0
        for i in range(k):
            u = int(ch_verts[ch, i])
            v = int(ch_verts[ch, i + 1])
            prod_p *= adj_p[u].get(v, 0.0)
            plan_tx += 1
            exp_tx += prod_p
            if pool.is_high_pra[v]:
                plan_hp += 1
                exp_hp += prod_p

    shat_rate = (shat_sum / cyc_lens.size) if cyc_lens.size > 0 else 0.0
    return exp_tx, exp_hp, shat_rate, plan_tx, plan_hp


def solve_ilp_packing(
    n_nodes: int,
    item_verts: np.ndarray,
    item_lens: np.ndarray,
    item_vals: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact Cycle+Chain Packing via SciPy HiGHS MILP."""
    n_items = item_lens.size
    if n_items == 0:
        return np.zeros(0, dtype=np.int32), 0.0

    rows, cols, data = [], [], []
    for i in range(n_items):
        k = int(item_lens[i])
        for j in range(k):
            v = int(item_verts[i, j])
            if v >= 0:
                rows.append(v)
                cols.append(i)
                data.append(1.0)
    mat = csc_matrix((data, (rows, cols)), shape=(n_nodes, n_items))
    res = milp(
        c=-np.asarray(item_vals, dtype=np.float64),
        integrality=np.ones(n_items, dtype=np.int32),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(mat, -np.inf, 1.0),
    )
    if not res.success:
        raise RuntimeError(f"HiGHS MILP failed: {res.message}")
    sel = (res.x > 0.5).astype(np.int32)
    return sel, float(-res.fun)


def solve_clearing(
    pool: ExchangePool,
    max_k: int = 3,
    max_chain_len: int = 4,
    failure_aware: bool = True,
    edge_p_override: np.ndarray | None = None,
    high_pra_weight: float = 1.0,
    internal_hospital_bonus: float = 0.0,
    solver: str = "ilp",
    max_cycles: int = 40000,
    max_chains: int = 40000,
) -> ClearingPlan:
    """Enumerate cycles & chains on C++17 core and solve exact weighted vertex-disjoint packing."""
    n = pool.n_nodes
    if n == 0 or pool.col_idx.size == 0:
        return ClearingPlan(
            np.empty((0, max_k), dtype=np.int32), np.empty(0, dtype=np.int32),
            np.empty((0, max(2, max_chain_len + 1)), dtype=np.int32), np.empty(0, dtype=np.int32),
            0.0, 0, 0, 0.0, 0.0, 0.0, 0, solver,
        )

    ep = pool.edge_p if edge_p_override is None else np.asarray(edge_p_override, dtype=np.float64)
    # Construct edge weights incorporating high-PRA priority & optional internal hospital IC bonus
    ew = np.where(pool.is_high_pra[pool.col_idx] == 1, float(high_pra_weight), 1.0)
    if internal_hospital_bonus != 0.0:
        same_h = (pool.hospital_id[pool.edge_src] == pool.hospital_id[pool.col_idx])
        ew = ew + np.where(same_h, float(internal_hospital_bonus), 0.0)

    cv, cl, c_det, c_exp = backend.enumerate_cycles(
        n, pool.row_ptr, pool.col_idx, ew, ep, pool.is_altruistic, max_k=max_k, max_cycles=max_cycles
    )
    if max_chain_len > 0 and np.any(pool.is_altruistic == 1):
        chv, chl, ch_det, ch_exp = backend.enumerate_chains(
            n, pool.row_ptr, pool.col_idx, ew, ep, pool.is_altruistic, max_len=max_chain_len, max_chains=max_chains
        )
    else:
        stride_ch = max(2, max_chain_len + 1)
        chv = np.empty((0, stride_ch), dtype=np.int32)
        chl = np.empty(0, dtype=np.int32)
        ch_det = np.empty(0, dtype=np.float64)
        ch_exp = np.empty(0, dtype=np.float64)

    n_c = cl.size
    n_ch = chl.size
    n_tot = n_c + n_ch
    if n_tot == 0:
        return ClearingPlan(cv, cl, chv, chl, 0.0, 0, 0, 0.0, 0.0, 0.0, 0, solver)

    # Separately cap cycles & chains (preserving all short cycles + highest-value chains)
    # so long-chain enumeration never starves 2/3-cycles and HiGHS solves in milliseconds.
    cap_c, cap_ch = 1500, 1500
    c_vals = c_exp if failure_aware else c_det
    ch_vals = ch_exp if failure_aware else ch_det
    if n_c > cap_c and solver == "ilp":
        keep_c = np.argpartition(-c_vals, cap_c)[:cap_c]
        cv, cl, c_vals = cv[keep_c], cl[keep_c], c_vals[keep_c]
        n_c = cl.size
    if n_ch > cap_ch and solver == "ilp":
        keep_ch = np.argpartition(-ch_vals, cap_ch)[:cap_ch]
        chv, chl, ch_vals = chv[keep_ch], chl[keep_ch], ch_vals[keep_ch]
        n_ch = chl.size

    n_tot = n_c + n_ch
    stride = max(max_k, chv.shape[1] if n_ch > 0 else max_k)
    all_verts = np.full((n_tot, stride), -1, dtype=np.int32)
    all_lens = np.empty(n_tot, dtype=np.int32)
    all_vals = np.empty(n_tot, dtype=np.float64)

    if n_c > 0:
        all_verts[:n_c, :max_k] = cv
        all_lens[:n_c] = cl
        all_vals[:n_c] = c_vals
    if n_ch > 0:
        all_verts[n_c:, : chv.shape[1]] = chv
        all_lens[n_c:] = chl + 1  # number of vertices occupied by the chain
        all_vals[n_c:] = ch_vals

    if solver == "bnb":
        sel, opt_val, _, _ = backend.solve_bnb_packing(n, all_verts, all_lens, all_vals, node_limit=3_000_000)
    else:
        sel, opt_val = solve_ilp_packing(n, all_verts, all_lens, all_vals)

    sel_c = np.nonzero(sel[:n_c])[0]
    sel_ch = np.nonzero(sel[n_c:])[0]
    out_cv = cv[sel_c] if sel_c.size > 0 else np.empty((0, max_k), dtype=np.int32)
    out_cl = cl[sel_c] if sel_c.size > 0 else np.empty(0, dtype=np.int32)
    out_chv = chv[sel_ch] if sel_ch.size > 0 else np.empty((0, chv.shape[1]), dtype=np.int32)
    out_chl = chl[sel_ch] if sel_ch.size > 0 else np.empty(0, dtype=np.int32)

    exp_tx, exp_hp, shat_rate, plan_tx, plan_hp = _compute_true_plan_expectations(pool, out_cv, out_cl, out_chv, out_chl)
    return ClearingPlan(
        cyc_verts=out_cv,
        cyc_lens=out_cl,
        ch_verts=out_chv,
        ch_lens=out_chl,
        objective_val=opt_val,
        planned_tx=plan_tx,
        planned_high_pra_tx=plan_hp,
        expected_true_tx=exp_tx,
        expected_true_high_pra_tx=exp_hp,
        expected_shatter_rate=shat_rate,
        n_candidates=n_tot,
        solver_used=solver,
    )
