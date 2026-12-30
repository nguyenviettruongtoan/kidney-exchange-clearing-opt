"""Tests for PyTorch calibrated risk predictor, dynamic pool simulation & hospital IC."""

import numpy as np
import pytest

from kep.dynamic import run_dynamic_simulation
from kep.pool import generate_pool
from kep.risk_model import brier_score, expected_calibration_error, fit_logistic_baseline, fit_torch_risk_mlp, predict_logistic


def test_torch_calibrated_mlp_beats_constant_predictor():
    pytest.importorskip("torch")
    xs, ps = [], []
    for s in range(12):
        pool = generate_pool(n_pairs=35, n_altruistic=1, base_fail_rate=0.28, seed=300 + s)
        xs.append(pool.edge_features)
        ps.append(pool.edge_p)
    X = np.vstack(xs)
    P = np.concatenate(ps)
    rng = np.random.default_rng(1)
    y = (rng.random(P.size) <= P).astype(np.float64)
    n_tr = int(0.75 * y.size)

    res = fit_torch_risk_mlp(X[:n_tr], y[:n_tr], epochs=70, seed=1)
    p_cal = res["predict"](X[n_tr:], calibrated=True)
    p_const = np.full(y.size - n_tr, float(np.mean(y[:n_tr])))
    assert brier_score(p_cal, y[n_tr:]) < brier_score(p_const, y[n_tr:])
    assert expected_calibration_error(p_cal, y[n_tr:]) < 0.08


def test_dynamic_simulation_runs_cleanly():
    res = run_dynamic_simulation(n_epochs=10, arrival_rate=6.0, exit_rate=0.10, batch_interval=1, seed=5)
    assert res["total_arrived"] > 0
    assert 0.0 <= res["match_rate"] <= 1.0
    assert 0.0 <= res["attrition_rate"] <= 1.0
