"""Multi-period dynamic kidney-exchange simulator (arrivals, attrition, batching, crossmatch execution)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pool import ABO_COMPAT, ABO_PROBS, ExchangePool, _sample_pra
from .solver import solve_clearing


@dataclass
class _NodeRec:
    uid: int
    donor_abo: int
    patient_abo: int
    pra: float
    is_alt: int
    hospital_id: int
    donor_age: float
    patient_age: float
    region: int
    arrival_t: int


def run_dynamic_simulation(
    n_epochs: int = 24,
    arrival_rate: float = 8.0,
    alt_arrival_prob: float = 0.25,
    exit_rate: float = 0.10,
    batch_interval: int = 1,
    base_fail_rate: float = 0.22,
    max_k: int = 3,
    max_chain_len: int = 4,
    failure_aware: bool = True,
    high_pra_weight: float = 1.0,
    seed: int = 100,
) -> dict:
    """Simulate a dynamic kidney exchange clearinghouse over T epochs using Common Random Numbers.
    Edges are realized once when pairs meet, persistent while both remain in the pool; when selected
    for surgery, each edge undergoes physical crossmatch testing (succeeds with prob edge_p).
    Failed pairs re-enter the pool (failed edges permanently removed!).
    """
    rng = np.random.default_rng(seed)
    base_logit = float(np.log((1.0 - base_fail_rate) / max(1e-6, base_fail_rate)))

    active: list[_NodeRec] = []
    edges: dict[tuple[int, int], float] = {}  # (uid_u, uid_v) -> true p_ok
    next_uid = 0

    total_arrived = 0
    total_high_pra_arrived = 0
    total_tx = 0
    total_high_pra_tx = 0
    total_attrited = 0
    total_shattered_cycles = 0
    total_attempted_cycles = 0
    wait_times: list[int] = []

    def add_node_edges(new_rec: _NodeRec) -> None:
        # Directed edges between new_rec and all existing active nodes
        for old in active:
            # new -> old (if old is not altruistic)
            if old.is_alt == 0 and ABO_COMPAT[new_rec.donor_abo, old.patient_abo]:
                if rng.random() <= 0.36 * (1.0 - old.pra):
                    hla_mm = float(rng.integers(0, 7)) / 6.0
                    age_gap = abs(new_rec.donor_age - old.patient_age) / 30.0
                    cross_reg = 1.0 if new_rec.region != old.region else 0.0
                    o_d = 1.0 if new_rec.donor_abo == 0 else 0.0
                    logit = base_logit - 1.35 * old.pra - 0.75 * hla_mm - 0.45 * cross_reg - 0.30 * age_gap - 0.90 * old.pra * hla_mm + 0.20 * o_d
                    edges[(new_rec.uid, old.uid)] = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(logit, -6.0, 6.0))), 0.12, 0.97))
            # old -> new (if new is not altruistic)
            if new_rec.is_alt == 0 and ABO_COMPAT[old.donor_abo, new_rec.patient_abo]:
                if rng.random() <= 0.36 * (1.0 - new_rec.pra):
                    hla_mm = float(rng.integers(0, 7)) / 6.0
                    age_gap = abs(old.donor_age - new_rec.patient_age) / 30.0
                    cross_reg = 1.0 if old.region != new_rec.region else 0.0
                    o_d = 1.0 if old.donor_abo == 0 else 0.0
                    logit = base_logit - 1.35 * new_rec.pra - 0.75 * hla_mm - 0.45 * cross_reg - 0.30 * age_gap - 0.90 * new_rec.pra * hla_mm + 0.20 * o_d
                    edges[(old.uid, new_rec.uid)] = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(logit, -6.0, 6.0))), 0.12, 0.97))

    for t in range(1, n_epochs + 1):
        # 1. Patient departures / attrition before new match run
        survivors = []
        for rec in active:
            if rec.is_alt == 0 and rng.random() < exit_rate:
                total_attrited += 1
            else:
                survivors.append(rec)
        active = survivors
        alive_uids = {r.uid for r in active}
        edges = {k: v for k, v in edges.items() if k[0] in alive_uids and k[1] in alive_uids}

        # 2. New incompatible pair arrivals
        n_new = int(rng.poisson(arrival_rate))
        for _ in range(n_new):
            while True:
                d_ab = int(rng.choice(4, p=ABO_PROBS))
                p_ab = int(rng.choice(4, p=ABO_PROBS))
                p_sens = float(_sample_pra(rng, 1)[0])
                if not (bool(ABO_COMPAT[d_ab, p_ab]) and rng.random() > p_sens):
                    break
            h_id = int(rng.integers(0, 6))
            rec = _NodeRec(
                uid=next_uid, donor_abo=d_ab, patient_abo=p_ab, pra=p_sens, is_alt=0,
                hospital_id=h_id, donor_age=float(np.clip(rng.normal(45, 11), 20, 72)),
                patient_age=float(np.clip(rng.normal(49, 12), 18, 76)), region=h_id % 4, arrival_t=t,
            )
            next_uid += 1
            add_node_edges(rec)
            active.append(rec)
            total_arrived += 1
            if p_sens >= 0.80:
                total_high_pra_arrived += 1

        if rng.random() < alt_arrival_prob:
            h_id = int(rng.integers(0, 6))
            rec = _NodeRec(
                uid=next_uid, donor_abo=int(rng.choice(4, p=ABO_PROBS)), patient_abo=-1, pra=0.0, is_alt=1,
                hospital_id=h_id, donor_age=float(np.clip(rng.normal(42, 10), 22, 68)),
                patient_age=0.0, region=h_id % 4, arrival_t=t,
            )
            next_uid += 1
            add_node_edges(rec)
            active.append(rec)

        # 3. Clearing run on batch schedule (and always at final epoch)
        if (t % batch_interval != 0) and (t != n_epochs):
            continue
        if len(active) < 2:
            continue

        n = len(active)
        uid_to_idx = {r.uid: i for i, r in enumerate(active)}
        adj_lists = [[] for _ in range(n)]
        for (uu, vv), p_ok in edges.items():
            iu, iv = uid_to_idx[uu], uid_to_idx[vv]
            adj_lists[iu].append((iv, p_ok))
        row_ptr = np.zeros(n + 1, dtype=np.int32)
        cols, srcs, ws, ps = [], [], [], []
        is_hp = np.array([1 if (r.is_alt == 0 and r.pra >= 0.80) else 0 for r in active], dtype=np.int32)
        is_alt = np.array([r.is_alt for r in active], dtype=np.int32)
        for iu in range(n):
            row_ptr[iu] = len(cols)
            for iv, p_ok in adj_lists[iu]:
                cols.append(iv)
                srcs.append(iu)
                ws.append(high_pra_weight if is_hp[iv] else 1.0)
                ps.append(p_ok)
        row_ptr[n] = len(cols)

        pool = ExchangePool(
            n_nodes=n,
            donor_abo=np.array([r.donor_abo for r in active], dtype=np.int32),
            patient_abo=np.array([r.patient_abo for r in active], dtype=np.int32),
            pra=np.array([r.pra for r in active], dtype=np.float64),
            is_high_pra=is_hp,
            is_altruistic=is_alt,
            hospital_id=np.array([r.hospital_id for r in active], dtype=np.int32),
            donor_age=np.array([r.donor_age for r in active], dtype=np.float64),
            patient_age=np.array([r.patient_age for r in active], dtype=np.float64),
            region=np.array([r.region for r in active], dtype=np.int32),
            row_ptr=row_ptr,
            col_idx=np.asarray(cols, dtype=np.int32),
            edge_src=np.asarray(srcs, dtype=np.int32),
            edge_w=np.asarray(ws, dtype=np.float64),
            edge_p=np.asarray(ps, dtype=np.float64),
            edge_features=np.zeros((len(cols), 6), dtype=np.float64),
        )

        plan = solve_clearing(
            pool, max_k=max_k, max_chain_len=max_chain_len,
            failure_aware=failure_aware, high_pra_weight=high_pra_weight,
            solver="ilp", max_cycles=6000, max_chains=6000,
        )

        matched_uids: set[int] = set()
        # Execute cycles (all-or-nothing)
        for c in range(plan.cyc_lens.size):
            total_attempted_cycles += 1
            k = int(plan.cyc_lens[c])
            c_edges = []
            ok = True
            for i in range(k):
                u_uid = active[int(plan.cyc_verts[c, i])].uid
                v_uid = active[int(plan.cyc_verts[c, (i + 1) % k])].uid
                c_edges.append((u_uid, v_uid))
                if rng.random() > edges.get((u_uid, v_uid), 0.0):
                    ok = False
                    edges.pop((u_uid, v_uid), None)
            if ok:
                for i in range(k):
                    rec = active[int(plan.cyc_verts[c, i])]
                    matched_uids.add(rec.uid)
                    total_tx += 1
                    if rec.pra >= 0.80:
                        total_high_pra_tx += 1
                    wait_times.append(t - rec.arrival_t)
            else:
                total_shattered_cycles += 1

        # Execute chains (sequential prefix truncation)
        for ch in range(plan.ch_lens.size):
            k = int(plan.ch_lens[ch])
            alt_rec = active[int(plan.ch_verts[ch, 0])]
            used_alt = False
            for i in range(k):
                u_rec = active[int(plan.ch_verts[ch, i])]
                v_rec = active[int(plan.ch_verts[ch, i + 1])]
                if rng.random() <= edges.get((u_rec.uid, v_rec.uid), 0.0):
                    used_alt = True
                    matched_uids.add(v_rec.uid)
                    total_tx += 1
                    if v_rec.pra >= 0.80:
                        total_high_pra_tx += 1
                    wait_times.append(t - v_rec.arrival_t)
                else:
                    edges.pop((u_rec.uid, v_rec.uid), None)
                    break
            if used_alt:
                matched_uids.add(alt_rec.uid)

        active = [r for r in active if r.uid not in matched_uids]
        alive_uids = {r.uid for r in active}
        edges = {k: v for k, v in edges.items() if k[0] in alive_uids and k[1] in alive_uids}

    return {
        "total_arrived": total_arrived,
        "total_tx": total_tx,
        "match_rate": total_tx / max(1, total_arrived),
        "high_pra_tx": total_high_pra_tx,
        "high_pra_rate": total_high_pra_tx / max(1, total_high_pra_arrived),
        "attrition_rate": total_attrited / max(1, total_arrived),
        "shatter_rate": total_shattered_cycles / max(1, total_attempted_cycles),
        "mean_wait": float(np.mean(wait_times)) if wait_times else 0.0,
    }
