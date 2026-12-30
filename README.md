# kidney-exchange-clearing-opt

[![CI](https://github.com/nguyenviettruongtoan/kidney-exchange-clearing-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenviettruongtoan/kidney-exchange-clearing-opt/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20native%20core-00599C.svg)](src/cpp/core.cpp)
[![PyTorch](https://img.shields.io/badge/PyTorch-Risk%20MLP-EE4C2C.svg)](src/kep/risk_model.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Failure-aware dynamic kidney exchange clearinghouse** combining a **native C++17 combinatorial core** (canonical cycle/chain enumeration, exact Branch-and-Bound packing, and CRN execution simulation up to **`87.6×`** faster than Python), **SciPy HiGHS MILP**, **High-PRA fairness optimization (Price of Fairness)**, **Ashlagi–Roth hospital incentive-compatibility analysis**, and **PyTorch calibrated crossmatch-risk prediction**.

---

## Key Empirical Highlights (All Real Multi-Seed Runs ± 95% CI)

UNOS/OPTN-calibrated pools ($N=52$ incompatible pairs + 3 altruistic NDDs, `base_fail = 30%`, 16 seeds):

| Policy | Planned Tx | Expected Realized Tx ±95% CI | Realization Ratio | Cycle Shatter Rate |
|---|---:|---:|---:|---:|
| **FA Cycles+Chains (L≤4)** | 16.75 | **3.41 ± 0.55** | **21.8%** | 83.4% |
| FA Cycles+Chains (L≤5) | 16.56 | 3.33 ± 0.53 | 21.5% | 83.7% |
| Det Cycles+Chains (L≤4) | 20.75 | 2.36 ± 0.40 | 11.8% | 90.1% |
| **Det Long Chains (L≤5)** *(collapse)* | 20.63 | **2.12 ± 0.44** | **10.5%** | **91.2%** |
| FA Cycles (k≤3) | 11.56 | 1.61 ± 0.42 | 14.9% | 84.4% |
| Det 2-Cycles | 8.63 | 1.31 ± 0.42 | 15.5% | 84.5% |
| **Det Cycles (k≤3)** *(collapse)* | 14.00 | **1.14 ± 0.36** | **8.7%** | **90.6%** |

* **Long-Cycle/Chain Collapse Paradox:** Deterministic 3-cycles realize *fewer* transplants than 2-cycles (`1.14` vs. `1.31`), and extending deterministic chains $L \le 4 \to 5$ drops realized transplants **-10.0%**. Failure-aware clearing (`FA L≤4`) achieves **+44.7%** over `Det L≤4` (scaling to **+47.3%** at `45%` failure).
* **Waiting-for-Thickness Attrition Trap:** In 20-epoch dynamic pools, delaying batching ($b = 1 \to 6$) reduces match rate **-30.1%** under 12% attrition (`9.37% → 6.55%`) and even under 2% attrition (`14.52% → 11.73%`).
* **Price of Fairness:** Weighting High-PRA (≥80%) patients by `w = 2.5` nearly doubles their access (**+98.9%**, `0.204 → 0.405`) at only **`4.3%`** efficiency cost (`w = 15` incurs `26.6%` PoF).
* **Hospital Strategic Hiding (Ashlagi–Roth 2014):** Hub hospital `H0` profitably withholds internal 2-cycles in **`21.4%`** of runs at `bonus = 0`; an internal-match IC bonus of `b = 0.50` drives profitable hiding to **`0.0%`**.
* **Honest Estimate-then-Optimize Result:** Learned risk predictors jump from naive deterministic's **`67.7%`** of Oracle to **`97.9%–99.6%`**, with regularized **Logistic Regression (`99.64%`)** slightly beating the PyTorch MLP (`97.90%`) on 6 tabular clinical features.
* **Native C++17 Core:** **`87.6×`** speedup on 20k-trial execution MC (`8.29 ms`), **`6.4×`** on $L=5$ chain enumeration (`0.40 ms`), exact BnB parity with HiGHS MILP (`< 1e-6`).

---

## Visual Summary

| Policy Benchmark & Planning Illusion | Crossmatch Failure Stress Test |
|---|---|
| ![Main benchmark](reports/figures/fig1_main_benchmark.png) | ![Failure sweep](reports/figures/fig2_failure_sweep.png) |

| Dynamic Batching Attrition Trap | Price of Fairness & Hospital IC |
|---|---|
| ![Dynamic batching](reports/figures/fig3_dynamic_batching.png) | ![Fairness and IC](reports/figures/fig4_fairness_and_ic.png) |

| Estimate-then-Optimize Risk Calibration | Native C++17 Core Speedup |
|---|---|
| ![ML Risk](reports/figures/fig5_ml_risk_calibration.png) | ![C++ Scaling](reports/figures/fig6_cpp_scaling.png) |

- Interactive Plotly CDN dashboard (`13.6 KB`): open [dashboard/index.html](dashboard/index.html)
- Full quantitative research paper: [PAPER.md](PAPER.md)

---

## Quick Start

```bash
python src/kep/build_cpp.py
PYTHONPATH=src pytest -v
PYTHONPATH=src python -m experiments.run_all
PYTHONPATH=src python -m experiments.render_artifacts
```

## Author

**Nguyen Viet Truong Toan** — Data Science Engineer @ HUIT  
GitHub: [@nguyenviettruongtoan](https://github.com/nguyenviettruongtoan)
