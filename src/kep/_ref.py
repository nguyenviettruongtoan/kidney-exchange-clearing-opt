"""Pure-Python reference mirror for exact parity testing and C++17 speedup benchmarks."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _build_adj(n_nodes: int, row_ptr: np.ndarray, col_idx: np.ndarray) -> list[dict[int, int]]:
    adj = [{} for _ in range(n_nodes)]
    for u in range(n_nodes):
        for e in range(int(row_ptr[u]), int(row_ptr[u + 1])):
            adj[u][int(col_idx[e])] = e
    return adj


def enumerate_cycles(
    n_nodes: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_w: np.ndarray,
    edge_p: np.ndarray,
    is_altruistic: np.ndarray,
    max_k: int = 3,
    max_cycles: int = 100000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    adj = _build_adj(n_nodes, row_ptr, col_idx)
    verts, lens, dets, exps = [], [], [], []
    for s in range(n_nodes):
        if is_altruistic[s]:
            continue
        for v1, e1 in adj[s].items():
            if v1 <= s or is_altruistic[v1]:
                continue
            if len(verts) >= max_cycles:
                break
            e_c2 = adj[v1].get(s, -1)
            if e_c2 >= 0:
                dw = float(edge_w[e1] + edge_w[e_c2])
                pr = float(edge_p[e1] * edge_p[e_c2])
                verts.append([s, v1] + [-1] * (max_k - 2))
                lens.append(2)
                dets.append(dw)
                exps.append(pr * dw)
            if max_k >= 3:
                for v2, e2 in adj[v1].items():
                    if v2 <= s or v2 == v1 or is_altruistic[v2]:
                        continue
                    if len(verts) >= max_cycles:
                        break
                    e_c3 = adj[v2].get(s, -1)
                    if e_c3 >= 0:
                        dw = float(edge_w[e1] + edge_w[e2] + edge_w[e_c3])
                        pr = float(edge_p[e1] * edge_p[e2] * edge_p[e_c3])
                        verts.append([s, v1, v2] + [-1] * (max_k - 3))
                        lens.append(3)
                        dets.append(dw)
                        exps.append(pr * dw)
                    if max_k >= 4:
                        for v3, e3 in adj[v2].items():
                            if v3 <= s or v3 in (v1, v2) or is_altruistic[v3]:
                                continue
                            if len(verts) >= max_cycles:
                                break
                            e_c4 = adj[v3].get(s, -1)
                            if e_c4 >= 0:
                                dw = float(edge_w[e1] + edge_w[e2] + edge_w[e3] + edge_w[e_c4])
                                pr = float(edge_p[e1] * edge_p[e2] * edge_p[e3] * edge_p[e_c4])
                                verts.append([s, v1, v2, v3])
                                lens.append(4)
                                dets.append(dw)
                                exps.append(pr * dw)
    if not verts:
        return (
            np.empty((0, max_k), dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.asarray(verts, dtype=np.int32),
        np.asarray(lens, dtype=np.int32),
        np.asarray(dets, dtype=np.float64),
        np.asarray(exps, dtype=np.float64),
    )


def enumerate_chains(
    n_nodes: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_w: np.ndarray,
    edge_p: np.ndarray,
    is_altruistic: np.ndarray,
    max_len: int = 4,
    max_chains: int = 100000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    adj = _build_adj(n_nodes, row_ptr, col_idx)
    stride = max_len + 1
    verts, lens, dets, exps = [], [], [], []
    visited = [False] * n_nodes

    def dfs(u: int, path: list[int], det_acc: float, exp_acc: float, prod_p: float) -> None:
        if len(verts) >= max_chains or len(path) - 1 >= max_len:
            return
        for v, e in adj[u].items():
            if visited[v] or is_altruistic[v]:
                continue
            if len(verts) >= max_chains:
                return
            nd = len(path)
            new_det = det_acc + float(edge_w[e])
            new_prod = prod_p * float(edge_p[e])
            new_exp = exp_acc + new_prod * float(edge_w[e])
            path.append(v)
            visited[v] = True
            verts.append(path + [-1] * (stride - len(path)))
            lens.append(nd)
            dets.append(new_det)
            exps.append(new_exp)
            if nd < max_len:
                dfs(v, path, new_det, new_exp, new_prod)
            path.pop()
            visited[v] = False

    for a in range(n_nodes):
        if not is_altruistic[a]:
            continue
        visited[a] = True
        dfs(a, [a], 0.0, 0.0, 1.0)
        visited[a] = False

    if not verts:
        return (
            np.empty((0, stride), dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.asarray(verts, dtype=np.int32),
        np.asarray(lens, dtype=np.int32),
        np.asarray(dets, dtype=np.float64),
        np.asarray(exps, dtype=np.float64),
    )


def solve_bnb_packing(
    n_nodes: int,
    item_verts: np.ndarray,
    item_lens: np.ndarray,
    item_vals: np.ndarray,
    node_limit: int = 2_000_000,
) -> Tuple[np.ndarray, float, bool, int]:
    n_items = item_lens.size
    out_sel = np.zeros(n_items, dtype=np.int32)
    if n_items == 0:
        return out_sel, 0.0, True, 0
    dens = item_vals / np.maximum(1, item_lens)
    order = np.argsort(-dens, kind="mergesort")
    vlists = [item_verts[i, : int(item_lens[i])].tolist() for i in order]
    vals = [float(item_vals[i]) for i in order]
    ds = [float(dens[i]) for i in order]

    used = [False] * n_nodes
    cur_sel = [0] * n_items
    best_sel = [0] * n_items
    best_val = 0.0
    for i in range(n_items):
        if vals[i] > 0.0 and not any(used[v] for v in vlists[i]):
            for v in vlists[i]:
                used[v] = True
            best_sel[i] = 1
            best_val += vals[i]
    used = [False] * n_nodes

    visited = 0
    hit_limit = False

    def rec(idx: int, cur_val: float, free_n: int) -> None:
        nonlocal best_val, best_sel, visited, hit_limit
        if hit_limit:
            return
        if node_limit > 0 and visited >= node_limit:
            hit_limit = True
            return
        visited += 1
        if cur_val > best_val + 1e-12:
            best_val = cur_val
            best_sel = cur_sel.copy()
        if idx >= n_items or free_n <= 0:
            return
        if cur_val + free_n * ds[idx] <= best_val + 1e-10:
            return
        if vals[idx] > 0.0 and not any(used[v] for v in vlists[idx]):
            for v in vlists[idx]:
                used[v] = True
            cur_sel[idx] = 1
            rec(idx + 1, cur_val + vals[idx], free_n - len(vlists[idx]))
            cur_sel[idx] = 0
            for v in vlists[idx]:
                used[v] = False
        rec(idx + 1, cur_val, free_n)

    rec(0, 0.0, n_nodes)
    for idx, flag in enumerate(best_sel):
        if flag:
            out_sel[order[idx]] = 1
    return out_sel, best_val, (not hit_limit), visited


def simulate_execution(
    n_nodes: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_p: np.ndarray,
    is_high_pra: np.ndarray,
    cyc_verts: np.ndarray,
    cyc_lens: np.ndarray,
    ch_verts: np.ndarray,
    ch_lens: np.ndarray,
    n_sims: int = 4000,
    seed: int = 42,
) -> dict:
    adj = _build_adj(n_nodes, row_ptr, col_idx)
    rng = np.random.default_rng(seed)
    tot_tx = tot_hp = tot_shat = tot_dep = 0.0
    n_c, n_ch = cyc_lens.size, ch_lens.size
    for _ in range(n_sims):
        tx = hp = shat = 0
        for c in range(n_c):
            k = int(cyc_lens[c])
            ok = True
            for i in range(k):
                u = int(cyc_verts[c, i])
                v = int(cyc_verts[c, (i + 1) % k])
                e = adj[u].get(v, -1)
                if e < 0 or rng.random() > edge_p[e]:
                    ok = False
                    break
            if ok:
                tx += k
                for i in range(k):
                    if is_high_pra[int(cyc_verts[c, i])]:
                        hp += 1
            else:
                shat += 1
        dsum = 0
        for ch in range(n_ch):
            k = int(ch_lens[ch])
            d = 0
            for i in range(k):
                u = int(ch_verts[ch, i])
                v = int(ch_verts[ch, i + 1])
                e = adj[u].get(v, -1)
                if e >= 0 and rng.random() <= edge_p[e]:
                    d += 1
                    tx += 1
                    if is_high_pra[v]:
                        hp += 1
                else:
                    break
            dsum += d
        tot_tx += tx
        tot_hp += hp
        if n_c > 0:
            tot_shat += shat / n_c
        if n_ch > 0:
            tot_dep += dsum / n_ch
    return {
        "mean_tx": tot_tx / n_sims,
        "mean_high_pra_tx": tot_hp / n_sims,
        "shatter_rate": tot_shat / n_sims,
        "mean_chain_depth": tot_dep / n_sims,
    }
