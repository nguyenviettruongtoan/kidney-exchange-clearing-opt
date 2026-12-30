"""Core mathematical correctness tests: exact BnB vs HiGHS ILP, cycle/chain expectations, execution MC."""

import numpy as np
import pytest

from kep import backend
from kep.pool import generate_pool
from kep.solver import solve_clearing


def test_bnb_matches_highs_ilp_exactly():
    for seed in (1, 2, 3):
        pool = generate_pool(n_pairs=24, n_altruistic=2, base_fail_rate=0.22, seed=seed)
        p_ilp = solve_clearing(pool, max_k=3, max_chain_len=3, failure_aware=True, solver="ilp")
        p_bnb = solve_clearing(pool, max_k=3, max_chain_len=3, failure_aware=True, solver="bnb")
        assert p_bnb.objective_val == pytest.approx(p_ilp.objective_val, rel=1e-6, abs=1e-6)


def test_deterministic_vs_failure_aware_expected_transplants():
    pool = generate_pool(n_pairs=45, n_altruistic=3, base_fail_rate=0.35, seed=10)
    p_det = solve_clearing(pool, max_k=3, max_chain_len=4, failure_aware=False, solver="ilp")
    p_fa = solve_clearing(pool, max_k=3, max_chain_len=4, failure_aware=True, solver="ilp")
    # Failure-aware MUST strictly dominate or equal deterministic in true expected realized transplants!
    assert p_fa.expected_true_tx >= p_det.expected_true_tx - 1e-9
    assert p_fa.expected_true_tx > p_det.expected_true_tx * 1.02


def test_mc_execution_matches_exact_expectation():
    pool = generate_pool(n_pairs=40, n_altruistic=2, base_fail_rate=0.25, seed=21)
    plan = solve_clearing(pool, max_k=3, max_chain_len=4, failure_aware=True, solver="ilp")
    mc = backend.simulate_execution(
        pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_p, pool.is_high_pra,
        plan.cyc_verts, plan.cyc_lens, plan.ch_verts, plan.ch_lens, n_sims=12000, seed=99,
    )
    assert abs(mc["mean_tx"] - plan.expected_true_tx) < 0.15
    assert abs(mc["mean_high_pra_tx"] - plan.expected_true_high_pra_tx) < 0.12


def test_cycle_uniqueness_and_vertex_disjointness():
    pool = generate_pool(n_pairs=35, n_altruistic=2, seed=7)
    plan = solve_clearing(pool, max_k=3, max_chain_len=4, failure_aware=True, solver="ilp")
    seen = set()
    for c in range(plan.cyc_lens.size):
        verts = plan.cyc_verts[c, : int(plan.cyc_lens[c])].tolist()
        assert len(verts) == len(set(verts))
        for v in verts:
            assert v not in seen
            seen.add(v)
    for ch in range(plan.ch_lens.size):
        verts = plan.ch_verts[ch, : int(plan.ch_lens[ch]) + 1].tolist()
        assert len(verts) == len(set(verts))
        assert pool.is_altruistic[verts[0]] == 1
        for v in verts:
            assert v not in seen
            seen.add(v)
