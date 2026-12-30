"""UNOS/OPTN-calibrated incompatible kidney-exchange pool & pairwise crossmatch generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Blood types: 0=O, 1=A, 2=B, 3=AB (US OPTN distribution)
ABO_PROBS = np.array([0.45, 0.40, 0.11, 0.04], dtype=np.float64)
# Compatibility matrix: ABO_COMPAT[donor, recipient] == 1 iff donor can donate to recipient
ABO_COMPAT = np.array([
    [1, 1, 1, 1],  # O donor -> all
    [0, 1, 0, 1],  # A donor -> A, AB
    [0, 0, 1, 1],  # B donor -> B, AB
    [0, 0, 0, 1],  # AB donor -> AB
], dtype=np.int32)


@dataclass
class ExchangePool:
    n_nodes: int
    donor_abo: np.ndarray          # (n_nodes,) int
    patient_abo: np.ndarray        # (n_nodes,) int (-1 for altruistic NDD)
    pra: np.ndarray                # (n_nodes,) float in [0, 1] (0 for altruistic)
    is_high_pra: np.ndarray        # (n_nodes,) int {0, 1}, PRA >= 0.80
    is_altruistic: np.ndarray      # (n_nodes,) int {0, 1}
    hospital_id: np.ndarray        # (n_nodes,) int
    donor_age: np.ndarray          # (n_nodes,) float
    patient_age: np.ndarray        # (n_nodes,) float
    region: np.ndarray             # (n_nodes,) int {0..3}
    # CSR directed compatibility graph
    row_ptr: np.ndarray            # (n_nodes + 1,) int32
    col_idx: np.ndarray            # (n_edges,) int32
    edge_src: np.ndarray           # (n_edges,) int32
    edge_w: np.ndarray             # (n_edges,) float64
    edge_p: np.ndarray             # (n_edges,) float64 (true crossmatch success prob)
    edge_features: np.ndarray      # (n_edges, 6) float64 for ML risk predictor


def _sample_pra(rng: np.random.Generator, size: int) -> np.ndarray:
    """Realistic trimodal UNOS PRA sensitization distribution (low 55%, med 20%, high >=0.80 25%)."""
    tier = rng.choice(3, size=size, p=[0.55, 0.20, 0.25])
    pra = np.empty(size, dtype=np.float64)
    for i, t in enumerate(tier):
        if t == 0:
            pra[i] = rng.uniform(0.0, 0.15)
        elif t == 1:
            pra[i] = rng.uniform(0.20, 0.70)
        else:
            pra[i] = rng.uniform(0.80, 0.96)
    return pra


def generate_pool(
    n_pairs: int,
    n_altruistic: int = 2,
    n_hospitals: int = 6,
    base_fail_rate: float = 0.22,
    seed: int = 42,
    high_pra_weight: float = 1.0,
) -> ExchangePool:
    """Generate an incompatible patient-donor exchange pool + altruistic NDDs with realistic
    ABO incompatibility, HLA sensitization, and heterogeneous post-match crossmatch failure probabilities.
    """
    rng = np.random.default_rng(seed)
    n_nodes = n_pairs + n_altruistic

    donor_abo = np.empty(n_nodes, dtype=np.int32)
    patient_abo = np.full(n_nodes, -1, dtype=np.int32)
    pra = np.zeros(n_nodes, dtype=np.float64)
    is_alt = np.zeros(n_nodes, dtype=np.int32)

    # Rejection-sample incompatible patient-donor pairs (as in real KEP pools)
    filled = 0
    while filled < n_pairs:
        d_ab = int(rng.choice(4, p=ABO_PROBS))
        p_ab = int(rng.choice(4, p=ABO_PROBS))
        p_sens = float(_sample_pra(rng, 1)[0])
        abo_ok = bool(ABO_COMPAT[d_ab, p_ab])
        tissue_ok = rng.random() > p_sens
        if not (abo_ok and tissue_ok):
            donor_abo[filled] = d_ab
            patient_abo[filled] = p_ab
            pra[filled] = p_sens
            filled += 1

    for a in range(n_pairs, n_nodes):
        donor_abo[a] = int(rng.choice(4, p=ABO_PROBS))
        is_alt[a] = 1

    is_high_pra = ((pra >= 0.80) & (is_alt == 0)).astype(np.int32)
    # Unequal hospital sizes (Zipf-like: 2 large hubs + smaller regional centers)
    hosp_probs = np.array([1.0 / (k + 1.0) ** 0.7 for k in range(n_hospitals)])
    hosp_probs /= hosp_probs.sum()
    hospital_id = rng.choice(n_hospitals, size=n_nodes, p=hosp_probs).astype(np.int32)
    donor_age = rng.normal(45.0, 11.0, size=n_nodes).clip(20.0, 72.0)
    patient_age = rng.normal(49.0, 12.0, size=n_nodes).clip(18.0, 76.0)
    region = (hospital_id % 4).astype(np.int32)

    # Build compatibility graph + feature-driven true crossmatch success probabilities
    # Log-odds calibrated around base_fail_rate (e.g. 0.22 -> baseline success 0.78)
    base_logit = float(np.log((1.0 - base_fail_rate) / max(1e-6, base_fail_rate)))

    row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
    cols: list[int] = []
    srcs: list[int] = []
    ws: list[float] = []
    ps: list[float] = []
    feats: list[list[float]] = []

    for u in range(n_nodes):
        row_ptr[u] = len(cols)
        for v in range(n_pairs):
            if u == v:
                continue
            if not ABO_COMPAT[donor_abo[u], patient_abo[v]]:
                continue
            # Virtual crossmatch compatibility (UNOS-realistic ~10-14% pool edge density)
            if rng.random() > 0.36 * (1.0 - pra[v]):
                continue
            # Edge exists in virtual pool! Now compute true physical crossmatch success prob
            hla_mm = float(rng.integers(0, 7)) / 6.0  # normalized HLA mismatch 0..1
            age_gap = abs(donor_age[u] - patient_age[v]) / 30.0
            cross_reg = 1.0 if region[u] != region[v] else 0.0
            cross_hosp = 1.0 if hospital_id[u] != hospital_id[v] else 0.0
            o_donor = 1.0 if donor_abo[u] == 0 else 0.0

            # Nonlinear true risk DGP (harder for linear models than MLP!)
            logit_ok = (
                base_logit
                - 1.35 * pra[v]
                - 0.75 * hla_mm
                - 0.45 * cross_reg
                - 0.30 * age_gap
                - 0.90 * (pra[v] * hla_mm)
                + 0.20 * o_donor
            )
            p_ok = float(1.0 / (1.0 + np.exp(-np.clip(logit_ok, -6.0, 6.0))))
            p_ok = float(np.clip(p_ok, 0.12, 0.97))

            w = high_pra_weight if is_high_pra[v] else 1.0
            cols.append(v)
            srcs.append(u)
            ws.append(w)
            ps.append(p_ok)
            feats.append([pra[v], hla_mm, age_gap, cross_reg, cross_hosp, o_donor])
    row_ptr[n_nodes] = len(cols)

    return ExchangePool(
        n_nodes=n_nodes,
        donor_abo=donor_abo,
        patient_abo=patient_abo,
        pra=pra,
        is_high_pra=is_high_pra,
        is_altruistic=is_alt,
        hospital_id=hospital_id,
        donor_age=donor_age,
        patient_age=patient_age,
        region=region,
        row_ptr=row_ptr,
        col_idx=np.asarray(cols, dtype=np.int32),
        edge_src=np.asarray(srcs, dtype=np.int32),
        edge_w=np.asarray(ws, dtype=np.float64),
        edge_p=np.asarray(ps, dtype=np.float64),
        edge_features=np.asarray(feats, dtype=np.float64).reshape(-1, 6),
    )


def build_subpool(pool: ExchangePool, keep_mask: np.ndarray, high_pra_weight: float = 1.0) -> ExchangePool:
    """Induce a subpool over vertices where keep_mask[v] == True (for hospital hiding / dynamic pools)."""
    idx_map = np.full(pool.n_nodes, -1, dtype=np.int32)
    kept = np.nonzero(keep_mask)[0]
    idx_map[kept] = np.arange(kept.size, dtype=np.int32)
    n_new = int(kept.size)

    row_ptr = np.zeros(n_new + 1, dtype=np.int32)
    cols, srcs, ws, ps, feats = [], [], [], [], []
    for new_u, old_u in enumerate(kept):
        row_ptr[new_u] = len(cols)
        for e in range(int(pool.row_ptr[old_u]), int(pool.row_ptr[old_u + 1])):
            old_v = int(pool.col_idx[e])
            new_v = int(idx_map[old_v])
            if new_v >= 0:
                cols.append(new_v)
                srcs.append(new_u)
                w = high_pra_weight if pool.is_high_pra[old_v] else 1.0
                ws.append(w)
                ps.append(float(pool.edge_p[e]))
                feats.append(pool.edge_features[e].tolist())
    row_ptr[n_new] = len(cols)

    return ExchangePool(
        n_nodes=n_new,
        donor_abo=pool.donor_abo[kept],
        patient_abo=pool.patient_abo[kept],
        pra=pool.pra[kept],
        is_high_pra=pool.is_high_pra[kept],
        is_altruistic=pool.is_altruistic[kept],
        hospital_id=pool.hospital_id[kept],
        donor_age=pool.donor_age[kept],
        patient_age=pool.patient_age[kept],
        region=pool.region[kept],
        row_ptr=row_ptr,
        col_idx=np.asarray(cols, dtype=np.int32),
        edge_src=np.asarray(srcs, dtype=np.int32),
        edge_w=np.asarray(ws, dtype=np.float64),
        edge_p=np.asarray(ps, dtype=np.float64),
        edge_features=np.asarray(feats, dtype=np.float64).reshape(-1, 6),
    )
