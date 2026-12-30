"""Cross-backend exact parity tests: native C++17 core vs pure-Python mirror."""

import numpy as np
import pytest

from kep import backend
from kep.pool import generate_pool


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_cycle_and_chain_enumeration_parity():
    pool = generate_pool(n_pairs=28, n_altruistic=2, base_fail_rate=0.25, seed=14)
    cv_c, cl_c, cd_c, ce_c = backend.enumerate_cycles(
        pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_k=3, force_ref=False
    )
    cv_p, cl_p, cd_p, ce_p = backend.enumerate_cycles(
        pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_k=3, force_ref=True
    )
    assert cl_c.size == cl_p.size
    assert np.array_equal(cv_c, cv_p)
    assert np.allclose(cd_c, cd_p, atol=1e-12)
    assert np.allclose(ce_c, ce_p, atol=1e-12)

    chv_c, chl_c, chd_c, che_c = backend.enumerate_chains(
        pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_len=3, force_ref=False
    )
    chv_p, chl_p, chd_p, che_p = backend.enumerate_chains(
        pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_len=3, force_ref=True
    )
    assert chl_c.size == chl_p.size
    assert np.array_equal(chv_c, chv_p)
    assert np.allclose(chd_c, chd_p, atol=1e-12)
    assert np.allclose(che_c, che_p, atol=1e-12)


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_bnb_parity():
    pool = generate_pool(n_pairs=20, n_altruistic=1, seed=19)
    cv, cl, _, ce = backend.enumerate_cycles(
        pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_k=3
    )
    _, v_cpp, opt_c, _ = backend.solve_bnb_packing(pool.n_nodes, cv, cl, ce, force_ref=False)
    _, v_ref, opt_r, _ = backend.solve_bnb_packing(pool.n_nodes, cv, cl, ce, force_ref=True)
    assert opt_c and opt_r
    assert v_cpp == pytest.approx(v_ref, abs=1e-10)
