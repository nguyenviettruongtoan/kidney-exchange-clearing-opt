# Failure-Aware Dynamic Kidney Exchange Clearing: Native C++17 Cycle/Chain Packing, Price of Fairness, Hospital Incentive Compatibility, and Calibrated Crossmatch-Risk Estimation

**Author:** Nguyen Viet Truong Toan (Data Science Engineer @ HUIT)  
**Repository:** `nguyenviettruongtoan/kidney-exchange-clearing-opt`  
**Date:** December 2026

---

## Abstract

Paired kidney exchange clearinghouses match incompatible patient–donor pairs and altruistic Non-Directed Donors (NDDs) into vertex-disjoint directed cycles and chains. Classical deterministic maximum-cardinality clearing (Roth–Sönmez–Ünver 2004) ignores heterogeneous physical crossmatch failures—an omission that causes planned 3-cycles to shatter all-or-nothing and long altruistic chains to truncate prematurely.

We build `kidney-exchange-clearing-opt`—a verified **native C++17** combinatorial clearinghouse core (canonical elementary $k$-cycle enumeration, sequential-truncation NDD chain enumeration, exact Branch-and-Bound set-packing verified against **SciPy HiGHS MILP**, and CRN execution Monte Carlo achieving up to **`87.6×`** speedup over a line-for-line Python mirror) integrated with UNOS/OPTN-calibrated ABO/PRA pools, a multi-period dynamic clearing simulator, a hospital strategic-hiding game (Ashlagi–Roth 2014), and a **PyTorch calibrated crossmatch-risk MLP**. Across multi-seed experiments with 95% Student-$t$ confidence intervals, we establish five empirical findings:

1. **The Long-Cycle/Chain Collapse Paradox:** On pools of $N=52$ incompatible pairs + 3 altruistic NDDs (`base_fail = 30%`, 16 seeds), deterministic 3-cycles (`Det Cycles k≤3`) realize **fewer** transplants than 2-cycles alone (`1.14` vs. `1.31`, shatter rate `90.6%`), and extending deterministic chains from $L \le 4$ to $L \le 5$ *reduces* realized transplants by **-10.0%** (`2.36 → 2.12`). **Failure-Aware Cycles+Chains (`FA L≤4`)** delivers **`3.41 ± 0.55`** expected realized transplants (**+44.7%** over `Det L≤4` and **+60.8%** over `Det L≤5`), with its relative advantage expanding from **`+6.0%`** at `5%` failure to **`+47.3%`** at `45%` failure.
2. **Waiting-for-Thickness Attrition Trap:** In a 20-epoch dynamic pool (10 seeds), delaying matching to accumulate thicker pools ($b = 1 \to 6$ epochs) **strictly degrades** cumulative match rates under both low (`2%`/epoch: `14.52% → 11.73%`) and high (`12%`/epoch: `9.37% → 6.55%`, **-30.1%** relative drop; patient attrition `56.6%–59.6%`) exit rates.
3. **Price of Fairness Frontier for Highly-Sensitized Patients (PRA ≥ 80%):** Prioritizing hard-to-match high-PRA patients with weight $w = 2.5$ **nearly doubles** their expected transplants (`0.204 → 0.405`, **+98.9%**) for only **`4.3%`** aggregate efficiency loss; extreme weights ($w = 15$) triple high-PRA access (`0.619`) at a steep **`26.6%`** Price of Fairness.
4. **Hospital Strategic Hiding & IC-Bonus Elimination:** Under neutral national clearing (`bonus = 0`), the largest hub hospital (`H0`) profitably withholds internal 2-cycles in **`21.4%`** of instances (average private gain `+0.015 tx`, social welfare loss `0.029 tx`). Introducing an internal-match priority bonus of **`b = 0.50`** eliminates profitable hiding completely (**`0.0%`** deviation rate) at a modest `-2.8%` truthful-welfare trade-off (`3.24 → 3.15`).
5. **Honest ML Finding — Parametric Risk vs. Neural MLP on Tabular Crossmatch Features:** Both Logistic Regression and PyTorch MLP leap from naive deterministic clearing's **`67.7%`** of Oracle efficiency to **`97.7%–99.6%`**. Notably, well-regularized **Logistic Regression (`98.7%–99.6%` of Oracle)** slightly edges out the 2-layer PyTorch MLP (`95.5%–97.9%`, Brier `0.226` vs. `0.229`) across $N \in [400, 5000]$ because the dominant clinical risk signal is monotonic in PRA and HLA mismatch.

---

## 1. Mathematical Formulation

### 1.1 Exact Failure-Aware Cycle and Chain Valuation
Let $G = (V, E)$ be a directed compatibility graph over incompatible patient–donor pairs $P$ and altruistic NDDs $A$ ($V = P \cup A$), with edge weights $w_e > 0$ and true physical crossmatch success probabilities $p_e \in (0, 1]$.
- **Directed Cycle $C = (e_1, \dots, e_k)$ ($k \le 3$):** Executes simultaneously (all-or-nothing), succeeding iff every edge passes crossmatch:
  $$U_{\text{FA}}(C) = \left(\prod_{r=1}^k p_{e_r}\right)\sum_{r=1}^k w_{e_r}, \qquad \text{Shatter}(C) = 1 - \prod_{r=1}^k p_{e_r}.$$
- **Altruistic NDD Chain $H = (e_1, \dots, e_L)$ ($L \le 5$):** Executes sequentially from an NDD root; if edge $e_m$ fails, the preceding $m - 1$ transplants still succeed (Dickerson–Procaccia–Sandholm 2013):
  $$U_{\text{FA}}(H) = \sum_{m=1}^L \left(\prod_{r=1}^m p_{e_r}\right) w_{e_m}.$$

### 1.2 Exact Vertex-Disjoint Set-Packing
Selecting a vertex-disjoint collection of cycles $\mathcal{C}$ and chains $\mathcal{H}$ solves:
$$\max_{x \in \{0, 1\}^{|\mathcal{C} \cup \mathcal{H}|}} \sum_{s \in \mathcal{C} \cup \mathcal{H}} U(s)\, x_s \qquad \text{s.t.} \quad \sum_{s \ni v} x_s \le 1 \quad (\forall v \in V).$$
Our C++17 core solves small-to-medium instances via exact density-ordered Branch-and-Bound (verified to `< 1e-6` against SciPy HiGHS MILP in `tests/test_core.py`), while large pools invoke HiGHS MILP on separately capped top cycle and chain candidates (`1,500 + 1,500`).

---

## 2. Empirical Results (All Real Multi-Seed Runs ± 95% CI)

### 2.1 Main Clearinghouse Policy Benchmark (Exp 1 — 16 seeds, $N=52$ pairs + 3 NDDs, `base_fail=30%`)

| Policy | Planned Tx | Expected Realized Tx ±95% CI | Realization Ratio | Cycle Shatter Rate | High-PRA Tx | Solve (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **FA Cycles+Chains (L≤4)** | 16.75 | **3.41 ± 0.55** | **21.8%** | 83.4% | 0.199 | 187.4 |
| FA Cycles+Chains (L≤5) | 16.56 | 3.33 ± 0.53 | 21.5% | 83.7% | 0.189 | 368.7 |
| Det Cycles+Chains (L≤4) | 20.75 | 2.36 ± 0.40 | 11.8% | 90.1% | 0.339 | 625.9 |
| **Det Long Chains (L≤5)** *(collapse)* | 20.63 | **2.12 ± 0.44** | **10.5%** | **91.2%** | 0.332 | 1,121.8 |
| FA Cycles (k≤3) | 11.56 | 1.61 ± 0.42 | 14.9% | 84.4% | 0.182 | 14.1 |
| FA 2-Cycles | 8.25 | 1.46 ± 0.43 | 18.2% | 81.8% | 0.153 | 4.8 |
| Det 2-Cycles | 8.63 | 1.31 ± 0.42 | 15.5% | 84.5% | 0.162 | 5.2 |
| **Det Cycles (k≤3)** *(collapse)* | 14.00 | **1.14 ± 0.36** | **8.7%** | **90.6%** | 0.202 | 16.4 |

### 2.2 Failure-Rate Stress Test (Exp 2 — 14 seeds, $N=48$ + 3 NDDs)

| Base Fail Rate | Det 2-Cycles | Det (k≤3, L≤4) | **FA (k≤3, L≤4)** | FA Gain vs. Det |
|---:|---:|---:|---:|---:|
| 5% | 5.44 | 13.43 | **14.23 ± 1.59** | +6.0% |
| 15% | 3.00 | 6.52 | **7.86 ± 0.93** | +20.6% |
| 25% | 1.77 | 3.76 | **4.94 ± 0.59** | +31.6% |
| 35% | 1.07 | 2.36 | **3.31 ± 0.39** | +40.5% |
| 45% | 0.65 | 1.55 | **2.28 ± 0.26** | **+47.3%** |

### 2.3 Fairness Frontier & Hospital IC-Bonus Mechanism (Exp 4 & 5 — 14 seeds)
- **Fairness Frontier:** `w=1.0` (`3.41` total, `0.204` high-PRA, `0.0%` PoF) → `w=2.5` (`3.28` total, `0.405` high-PRA, **`4.3%` PoF**) → `w=4.0` (`3.07` total, `0.503` high-PRA, `10.4%` PoF) → `w=15.0` (`2.48` total, `0.619` high-PRA, `26.6%` PoF).
- **Hospital Hiding (`H0`):** `bonus=0.00` (**`21.4%`** profitable hiding, gain `+0.015`, SW loss `0.029`) → `bonus=0.25` (`7.1%`, gain `-0.025`) → **`bonus=0.50` (`0.0%` hiding, truthful SW `3.15` vs. `3.24`)**.

### 2.4 Estimate-then-Optimize Crossmatch Risk & C++17 Scaling (Exp 6)
- **Estimate-then-Optimize ($N=5{,}000$, 10 seeds):** `Naive Det (p=1)`: `67.66% ± 11.29%` of Oracle; `Constant Mean`: `75.74%`; **`Logistic Regression`: `99.64% ± 0.51%`** (Brier `0.2262`); `PyTorch MLP (calibrated)`: `97.90% ± 1.77%` (Brier `0.2287`).
- **Native C++17 Speedup vs. Python Mirror:** Execution MC Eval (`20,000` trials): **`87.6×`** (`726.4 ms → 8.29 ms`), Chain Enumeration ($L=5$): **`6.4×`** (`2.55 ms → 0.40 ms`), Cycle Enumeration ($N=60$): **`2.0×`** (`0.92 ms → 0.46 ms`).

---

## 3. Honest Limitations & Future Work
1. **Candidate Capping for Dense Long Chains:** Capping enumerated chains at `1,500` keeps HiGHS ILP fast (`< 0.4 s`) but causes `FA L≤5` (`3.33`) to fall slightly below `FA L≤4` (`3.41`) when longer suboptimal chains crowd out intermediate chains; full Branch-and-Price column generation (Dickerson et al. 2016) avoids explicit enumeration entirely.
2. **Independent Edge Failures:** Real-world donor/patient withdrawals create *vertex-correlated* failures in addition to edge-level crossmatch failures; extending our C++17 expected-utility kernel to joint vertex+edge survival is immediate future work.
3. **Synthetic OPTN Calibration:** Pools match published UNOS/OPTN ABO/PRA marginals to provide ground-truth expected-transplant oracles rather than confidential hospital registry data.

---

## 4. References
- Ashlagi, I., & Roth, A. E. (2014). Free riding and participation in large scale, multi-hospital kidney exchange. *Theoretical Economics*, 9(3), 817–863.
- Bertsimas, D., Farias, V. F., & Trichakis, N. (2011). The price of fairness. *Operations Research*, 59(1), 17–31.
- Dickerson, J. P., Procaccia, A. D., & Sandholm, T. (2013). Failure-aware kidney exchange. *ACM EC*, 323–340.
- Roth, A. E., Sönmez, T., & Ünver, M. U. (2004). Kidney exchange. *Quarterly Journal of Economics*, 119(2), 457–488.
