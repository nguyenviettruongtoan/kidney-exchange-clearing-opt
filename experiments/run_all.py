"""Full & --quick reproducible benchmark suite for kidney-exchange-clearing-opt."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from kep import CPP_AVAILABLE, active_backend, backend
from kep.dynamic import run_dynamic_simulation
from kep.pool import build_subpool, generate_pool
from kep.risk_model import (
    brier_score,
    expected_calibration_error,
    fit_logistic_baseline,
    fit_torch_risk_mlp,
    predict_logistic,
)
from kep.solver import solve_clearing
from kep.stats import mean_ci95


def run_exp1_main_benchmark(out_dir: Path, n_seeds: int) -> dict:
    print("[Exp 1] Main clearinghouse policy benchmark (cycles, chains, failure-aware)...")
    policies = [
        ("Det 2-Cycles", 2, 0, False),
        ("Det Cycles (k≤3)", 3, 0, False),
        ("Det Cycles+Chains (L≤4)", 3, 4, False),
        ("Det Long Chains (L≤5)", 3, 5, False),
        ("FA 2-Cycles", 2, 0, True),
        ("FA Cycles (k≤3)", 3, 0, True),
        ("FA Cycles+Chains (L≤4)", 3, 4, True),
        ("FA Cycles+Chains (L≤5)", 3, 5, True),
    ]
    buckets = {name: [] for name, *_ in policies}
    for s in range(n_seeds):
        pool = generate_pool(n_pairs=52, n_altruistic=3, n_hospitals=6, base_fail_rate=0.30, seed=1000 + s)
        for name, mk, ml, fa in policies:
            t0 = time.perf_counter()
            plan = solve_clearing(pool, max_k=mk, max_chain_len=ml, failure_aware=fa, solver="ilp", max_cycles=30000, max_chains=30000)
            ms = (time.perf_counter() - t0) * 1000.0
            buckets[name].append({
                "planned_tx": plan.planned_tx,
                "exp_tx": plan.expected_true_tx,
                "realization_ratio": plan.expected_true_tx / max(1, plan.planned_tx),
                "shatter_rate": plan.expected_shatter_rate,
                "exp_hp_tx": plan.expected_true_high_pra_tx,
                "solve_ms": ms,
            })

    rows = []
    for name, mk, ml, fa in policies:
        rec = {"policy": name, "max_k": mk, "max_chain_len": ml, "failure_aware": fa, "n_seeds": n_seeds}
        for col in ["planned_tx", "exp_tx", "realization_ratio", "shatter_rate", "exp_hp_tx", "solve_ms"]:
            mu, hw, _ = mean_ci95([d[col] for d in buckets[name]])
            rec[f"{col}_mean"] = mu
            rec[f"{col}_ci95"] = hw
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "main_benchmark.csv", index=False)
    best = str(df.loc[df["exp_tx_mean"].idxmax(), "policy"])
    return {"best_policy": best, "best_exp_tx": float(df["exp_tx_mean"].max())}


def run_exp2_failure_sweep(out_dir: Path, n_seeds: int) -> dict:
    print("[Exp 2] Crossmatch failure-rate sweep (Long-Cycle/Chain Collapse Paradox)...")
    rows = []
    for pf in [0.05, 0.15, 0.25, 0.35, 0.45]:
        for name, mk, ml, fa in [
            ("Det 2-Cycles", 2, 0, False),
            ("Det Cycles+Chains (k≤3,L≤4)", 3, 4, False),
            ("FA Cycles+Chains (k≤3,L≤4)", 3, 4, True),
        ]:
            exps, shats, plans = [], [], []
            for s in range(n_seeds):
                pool = generate_pool(n_pairs=48, n_altruistic=3, base_fail_rate=pf, seed=2000 + s)
                p = solve_clearing(pool, max_k=mk, max_chain_len=ml, failure_aware=fa, solver="ilp", max_cycles=25000, max_chains=25000)
                exps.append(p.expected_true_tx)
                shats.append(p.expected_shatter_rate)
                plans.append(p.planned_tx)
            rows.append({
                "base_fail_rate": pf,
                "policy": name,
                "exp_tx_mean": mean_ci95(exps)[0],
                "exp_tx_ci95": mean_ci95(exps)[1],
                "shatter_rate_mean": mean_ci95(shats)[0],
                "planned_tx_mean": mean_ci95(plans)[0],
            })
    pd.DataFrame(rows).to_csv(out_dir / "failure_sweep.csv", index=False)
    return {"fail_rates_tested": 5}


def run_exp3_dynamic_batching(out_dir: Path, n_seeds: int, n_epochs: int) -> dict:
    print("[Exp 3] Dynamic multi-period batching vs patient attrition trap...")
    rows = []
    for exit_r, regime in [(0.02, "Low Attrition (2%/epoch)"), (0.12, "High Attrition (12%/epoch)")]:
        for b in [1, 2, 4, 6]:
            for fa, pol in [(False, "Deterministic"), (True, "Failure-Aware")]:
                txs, mrates, attrits, waits = [], [], [], []
                for s in range(n_seeds):
                    r = run_dynamic_simulation(
                        n_epochs=n_epochs, arrival_rate=4.5, alt_arrival_prob=0.25,
                        exit_rate=exit_r, batch_interval=b, base_fail_rate=0.25,
                        max_k=3, max_chain_len=3, failure_aware=fa, seed=3000 + s,
                    )
                    txs.append(r["total_tx"])
                    mrates.append(r["match_rate"])
                    attrits.append(r["attrition_rate"])
                    waits.append(r["mean_wait"])
                rows.append({
                    "regime": regime,
                    "exit_rate": exit_r,
                    "batch_interval": b,
                    "policy": pol,
                    "total_tx_mean": mean_ci95(txs)[0],
                    "total_tx_ci95": mean_ci95(txs)[1],
                    "match_rate_mean": mean_ci95(mrates)[0],
                    "match_rate_ci95": mean_ci95(mrates)[1],
                    "attrition_rate_mean": mean_ci95(attrits)[0],
                    "mean_wait_mean": mean_ci95(waits)[0],
                })
    pd.DataFrame(rows).to_csv(out_dir / "dynamic_batching.csv", index=False)
    return {"epochs": n_epochs}


def run_exp4_fairness_frontier(out_dir: Path, n_seeds: int) -> dict:
    print("[Exp 4] High-PRA fairness Pareto frontier (Price of Fairness)...")
    rows = []
    base_tot_per_seed = []
    weights = [1.0, 1.5, 2.5, 4.0, 8.0, 15.0]
    for w in weights:
        tots, hps, pofs = [], [], []
        for s in range(n_seeds):
            pool = generate_pool(n_pairs=52, n_altruistic=3, base_fail_rate=0.28, seed=4000 + s)
            plan = solve_clearing(pool, max_k=3, max_chain_len=4, failure_aware=True, high_pra_weight=w, solver="ilp", max_cycles=25000, max_chains=25000)
            tots.append(plan.expected_true_tx)
            hps.append(plan.expected_true_high_pra_tx)
            if w == 1.0:
                base_tot_per_seed.append(plan.expected_true_tx)
            else:
                bt = base_tot_per_seed[s]
                pofs.append((bt - plan.expected_true_tx) / max(1e-6, bt))
        rows.append({
            "high_pra_weight": w,
            "exp_tx_mean": mean_ci95(tots)[0],
            "exp_tx_ci95": mean_ci95(tots)[1],
            "exp_hp_tx_mean": mean_ci95(hps)[0],
            "exp_hp_tx_ci95": mean_ci95(hps)[1],
            "price_of_fairness_mean": 0.0 if w == 1.0 else mean_ci95(pofs)[0],
        })
    pd.DataFrame(rows).to_csv(out_dir / "fairness_frontier.csv", index=False)
    return {"weights_tested": len(weights)}


def _count_hospital_exp_tx(pool, plan, hosp_id: int) -> float:
    """Exact expected realized transplants specifically for patients belonging to hosp_id."""
    adj_p = [{} for _ in range(pool.n_nodes)]
    for u in range(pool.n_nodes):
        for e in range(int(pool.row_ptr[u]), int(pool.row_ptr[u + 1])):
            adj_p[u][int(pool.col_idx[e])] = float(pool.edge_p[e])
    tot = 0.0
    for c in range(plan.cyc_lens.size):
        k = int(plan.cyc_lens[c])
        prod_p = 1.0
        h_cnt = 0
        for i in range(k):
            u, v = int(plan.cyc_verts[c, i]), int(plan.cyc_verts[c, (i + 1) % k])
            prod_p *= adj_p[u].get(v, 0.0)
            if pool.hospital_id[v] == hosp_id:
                h_cnt += 1
        tot += prod_p * h_cnt
    for ch in range(plan.ch_lens.size):
        k = int(plan.ch_lens[ch])
        prod_p = 1.0
        for i in range(k):
            u, v = int(plan.ch_verts[ch, i]), int(plan.ch_verts[ch, i + 1])
            prod_p *= adj_p[u].get(v, 0.0)
            if pool.hospital_id[v] == hosp_id:
                tot += prod_p
    return tot


def run_exp5_hospital_ic(out_dir: Path, n_seeds: int) -> dict:
    print("[Exp 5] Hospital strategic hiding & IC-bonus mechanism (Ashlagi-Roth 2014)...")
    rows = []
    for bonus in [0.0, 0.25, 0.50, 1.00]:
        dev_flags, h0_gains, sw_losses, sw_truths = [], [], [], []
        for s in range(n_seeds):
            pool = generate_pool(n_pairs=54, n_altruistic=2, n_hospitals=5, base_fail_rate=0.25, seed=5000 + s)
            # Truthful clearing
            plan_tr = solve_clearing(
                pool, max_k=3, max_chain_len=3, failure_aware=True,
                internal_hospital_bonus=bonus, solver="ilp", max_cycles=25000, max_chains=25000,
            )
            h0_tr = _count_hospital_exp_tx(pool, plan_tr, hosp_id=0)
            sw_tr = plan_tr.expected_true_tx

            # Strategic deviation by hub hospital 0: internally match its own 2-cycles first, report remainder!
            h0_mask = (pool.hospital_id == 0) & (pool.is_altruistic == 0)
            if np.sum(h0_mask) >= 2:
                sub_h0 = build_subpool(pool, h0_mask)
                plan_int = solve_clearing(sub_h0, max_k=2, max_chain_len=0, failure_aware=True, solver="ilp")
                h0_int_tx = plan_int.expected_true_tx
                # Map matched internal nodes back to global indices to hide them
                h0_global = np.nonzero(h0_mask)[0]
                hidden = np.zeros(pool.n_nodes, dtype=bool)
                for c in range(plan_int.cyc_lens.size):
                    for i in range(int(plan_int.cyc_lens[c])):
                        hidden[h0_global[int(plan_int.cyc_verts[c, i])]] = True
                rem_pool = build_subpool(pool, ~hidden)
                plan_rem = solve_clearing(
                    rem_pool, max_k=3, max_chain_len=3, failure_aware=True,
                    internal_hospital_bonus=bonus, solver="ilp", max_cycles=25000, max_chains=25000,
                )
                h0_dev = h0_int_tx + _count_hospital_exp_tx(rem_pool, plan_rem, hosp_id=0)
                sw_dev = h0_int_tx + plan_rem.expected_true_tx
            else:
                h0_dev, sw_dev = h0_tr, sw_tr

            gain = h0_dev - h0_tr
            dev_flags.append(1.0 if gain > 1e-3 else 0.0)
            h0_gains.append(gain)
            sw_losses.append(sw_tr - sw_dev)
            sw_truths.append(sw_tr)

        rows.append({
            "internal_bonus": bonus,
            "profitable_hiding_rate": mean_ci95(dev_flags)[0],
            "h0_gain_mean": mean_ci95(h0_gains)[0],
            "h0_gain_ci95": mean_ci95(h0_gains)[1],
            "social_welfare_loss_mean": mean_ci95(sw_losses)[0],
            "truthful_sw_mean": mean_ci95(sw_truths)[0],
        })
    pd.DataFrame(rows).to_csv(out_dir / "hospital_ic.csv", index=False)
    return {"bonuses_tested": 4}


def run_exp6_ml_risk_and_cpp_benchmark(out_dir: Path, n_seeds: int, hist_sizes: list[int]) -> dict:
    print("[Exp 6] PyTorch calibrated crossmatch-risk Estimate-then-Optimize & C++17 speedup...")
    # Pre-generate a large pool of historical edge outcomes for slicing
    xs_all, ps_all = [], []
    for k in range(35):
        p = generate_pool(n_pairs=45, n_altruistic=2, base_fail_rate=0.30, seed=6000 + k)
        xs_all.append(p.edge_features)
        ps_all.append(p.edge_p)
    X_big = np.vstack(xs_all)
    P_big = np.concatenate(ps_all)

    rows_ml = []
    for n_hist in hist_sizes:
        buckets: dict[str, list[dict]] = {
            m: [] for m in [
                "Naive Det (p=1)",
                "Constant Mean Prob",
                "Logistic Regression",
                "PyTorch MLP (uncal)",
                "PyTorch MLP (calibrated)",
                "Oracle True Prob",
            ]
        }
        for s in range(n_seeds):
            rng = np.random.default_rng(6500 + n_hist + s * 17)
            idx = rng.choice(P_big.size, size=min(n_hist, P_big.size), replace=False)
            X_tr = X_big[idx]
            y_tr = (rng.random(idx.size) <= P_big[idx]).astype(np.float64)

            # Test pool (unseen!)
            test_pool = generate_pool(n_pairs=48, n_altruistic=3, base_fail_rate=0.30, seed=6800 + s)
            X_te = test_pool.edge_features
            y_te = (rng.random(test_pool.edge_p.size) <= test_pool.edge_p).astype(np.float64)

            w_log, b_log = fit_logistic_baseline(X_tr, y_tr)
            p_log = predict_logistic(X_te, w_log, b_log)
            mlp_res = fit_torch_risk_mlp(X_tr, y_tr, epochs=75, lr=1.5e-2, seed=s)
            p_mlp_u = mlp_res["predict"](X_te, calibrated=False)
            p_mlp_c = mlp_res["predict"](X_te, calibrated=True)
            p_const = np.full_like(test_pool.edge_p, float(np.mean(y_tr)))
            p_ones = np.ones_like(test_pool.edge_p)

            plan_or = solve_clearing(test_pool, max_k=3, max_chain_len=4, failure_aware=True, edge_p_override=test_pool.edge_p, solver="ilp", max_cycles=25000, max_chains=25000)
            or_tx = plan_or.expected_true_tx

            for m_name, p_hat, fa in [
                ("Naive Det (p=1)", p_ones, False),
                ("Constant Mean Prob", p_const, True),
                ("Logistic Regression", p_log, True),
                ("PyTorch MLP (uncal)", p_mlp_u, True),
                ("PyTorch MLP (calibrated)", p_mlp_c, True),
                ("Oracle True Prob", test_pool.edge_p, True),
            ]:
                pl = plan_or if m_name == "Oracle True Prob" else solve_clearing(
                    test_pool, max_k=3, max_chain_len=4, failure_aware=fa, edge_p_override=p_hat,
                    solver="ilp", max_cycles=25000, max_chains=25000,
                )
                buckets[m_name].append({
                    "brier": brier_score(p_hat, y_te),
                    "ece": expected_calibration_error(p_hat, y_te),
                    "exp_tx": pl.expected_true_tx,
                    "pct_oracle": 100.0 * pl.expected_true_tx / max(1e-6, or_tx),
                })

        for m_name, recs in buckets.items():
            rows_ml.append({
                "n_hist": n_hist,
                "method": m_name,
                "brier_mean": mean_ci95([r["brier"] for r in recs])[0],
                "ece_mean": mean_ci95([r["ece"] for r in recs])[0],
                "exp_tx_mean": mean_ci95([r["exp_tx"] for r in recs])[0],
                "exp_tx_ci95": mean_ci95([r["exp_tx"] for r in recs])[1],
                "pct_oracle_mean": mean_ci95([r["pct_oracle"] for r in recs])[0],
                "pct_oracle_ci95": mean_ci95([r["pct_oracle"] for r in recs])[1],
            })
    pd.DataFrame(rows_ml).to_csv(out_dir / "ml_risk_benchmark.csv", index=False)

    # C++17 vs pure-Python benchmark
    rows_bm = []
    for n_p in [30, 45, 60]:
        pool = generate_pool(n_pairs=n_p, n_altruistic=3, base_fail_rate=0.25, seed=7000 + n_p)
        t0 = time.perf_counter()
        backend.enumerate_cycles(pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_k=3, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.enumerate_cycles(pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_k=3, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Cycle Enumeration (k≤3)", "size": n_p, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    for ml in [3, 4, 5]:
        pool = generate_pool(n_pairs=45, n_altruistic=3, base_fail_rate=0.25, seed=7100)
        t0 = time.perf_counter()
        backend.enumerate_chains(pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_len=ml, max_chains=50000, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.enumerate_chains(pool.n_nodes, pool.row_ptr, pool.col_idx, pool.edge_w, pool.edge_p, pool.is_altruistic, max_len=ml, max_chains=50000, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Chain Enumeration", "size": ml, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    # BnB Packing
    pool_b = generate_pool(n_pairs=24, n_altruistic=1, base_fail_rate=0.25, seed=7200)
    cv, cl, _, ce = backend.enumerate_cycles(pool_b.n_nodes, pool_b.row_ptr, pool_b.col_idx, pool_b.edge_w, pool_b.edge_p, pool_b.is_altruistic, max_k=3)
    t0 = time.perf_counter()
    backend.solve_bnb_packing(pool_b.n_nodes, cv, cl, ce, force_ref=True)
    t_py = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    backend.solve_bnb_packing(pool_b.n_nodes, cv, cl, ce, force_ref=False)
    t_cpp = (time.perf_counter() - t0) * 1000.0
    rows_bm.append({"kernel": "Exact BnB Packing", "size": int(cl.size), "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    # Execution MC
    pool_m = generate_pool(n_pairs=50, n_altruistic=3, base_fail_rate=0.28, seed=7300)
    plan_m = solve_clearing(pool_m, max_k=3, max_chain_len=4, failure_aware=True, solver="ilp")
    for n_sim in [5000, 20000]:
        t0 = time.perf_counter()
        backend.simulate_execution(pool_m.n_nodes, pool_m.row_ptr, pool_m.col_idx, pool_m.edge_p, pool_m.is_high_pra, plan_m.cyc_verts, plan_m.cyc_lens, plan_m.ch_verts, plan_m.ch_lens, n_sims=n_sim, seed=1, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.simulate_execution(pool_m.n_nodes, pool_m.row_ptr, pool_m.col_idx, pool_m.edge_p, pool_m.is_high_pra, plan_m.cyc_verts, plan_m.cyc_lens, plan_m.ch_verts, plan_m.ch_lens, n_sims=n_sim, seed=1, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Execution MC Eval", "size": n_sim, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    pd.DataFrame(rows_bm).to_csv(out_dir / "cpp_benchmark.csv", index=False)
    return {"max_speedup": float(max(r["speedup"] for r in rows_bm)), "backend": active_backend()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else (Path("reports/quick") if args.quick else Path("reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    if args.quick:
        n_seeds, n_dyn, n_epochs, hist_sizes = 3, 3, 10, [400, 1500]
    else:
        n_seeds, n_dyn, n_epochs, hist_sizes = 16, 10, 20, [400, 1500, 5000]

    print(f"=== kidney-exchange-clearing-opt | mode={'quick' if args.quick else 'full'} | backend={active_backend()} (CPP={CPP_AVAILABLE}) ===")
    s1 = run_exp1_main_benchmark(out_dir, n_seeds=n_seeds)
    s2 = run_exp2_failure_sweep(out_dir, n_seeds=min(n_seeds, 14))
    s3 = run_exp3_dynamic_batching(out_dir, n_seeds=n_dyn, n_epochs=n_epochs)
    s4 = run_exp4_fairness_frontier(out_dir, n_seeds=min(n_seeds, 14))
    s5 = run_exp5_hospital_ic(out_dir, n_seeds=min(n_seeds, 14))
    s6 = run_exp6_ml_risk_and_cpp_benchmark(out_dir, n_seeds=min(n_seeds, 10), hist_sizes=hist_sizes)

    elapsed = time.perf_counter() - t_start
    meta = {
        "mode": "quick" if args.quick else "full",
        "backend": active_backend(),
        "cpp_available": CPP_AVAILABLE,
        "elapsed_seconds": round(elapsed, 2),
        "n_seeds": n_seeds,
        "exp1": s1, "exp2": s2, "exp3": s3, "exp4": s4, "exp5": s5, "exp6": s6,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Done in {elapsed:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()
