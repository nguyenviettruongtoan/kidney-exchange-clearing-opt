"""Runtime ctypes GIL-free loader for the native C++17 KEP core with Python fallback."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Tuple

import numpy as np

from . import _ref
from .build_cpp import library_path

_LIB = None
CPP_AVAILABLE = False


def _load_library():
    global _LIB, CPP_AVAILABLE
    p: Path = library_path()
    if not p.exists():
        return None
    try:
        lib = ctypes.CDLL(str(p))
    except OSError:
        return None

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.kep_enumerate_cycles.argtypes = [
        ctypes.c_int32, c_i32_p, c_i32_p, c_f64_p, c_f64_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, c_i32_p, c_i32_p, c_f64_p, c_f64_p,
    ]
    lib.kep_enumerate_cycles.restype = ctypes.c_int32

    lib.kep_enumerate_chains.argtypes = [
        ctypes.c_int32, c_i32_p, c_i32_p, c_f64_p, c_f64_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, c_i32_p, c_i32_p, c_f64_p, c_f64_p,
    ]
    lib.kep_enumerate_chains.restype = ctypes.c_int32

    lib.kep_solve_bnb_packing.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_i32_p, c_i32_p, c_f64_p,
        ctypes.c_int64, c_i32_p, c_f64_p, c_i32_p, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.kep_solve_bnb_packing.restype = ctypes.c_int32

    lib.kep_simulate_execution.argtypes = [
        ctypes.c_int32, c_i32_p, c_i32_p, c_f64_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, c_i32_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, c_i32_p, c_i32_p,
        ctypes.c_int32, ctypes.c_uint64, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.kep_simulate_execution.restype = ctypes.c_int32

    _LIB = lib
    CPP_AVAILABLE = True
    return lib


_load_library()


def active_backend() -> str:
    return "cpp17" if CPP_AVAILABLE else "python"


def _i32p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if arr.size > 0 else ctypes.POINTER(ctypes.c_int32)()


def _f64p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if arr.size > 0 else ctypes.POINTER(ctypes.c_double)()


def enumerate_cycles(
    n_nodes: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_w: np.ndarray,
    edge_p: np.ndarray,
    is_altruistic: np.ndarray,
    max_k: int = 3,
    max_cycles: int = 100000,
    force_ref: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
    ci = np.ascontiguousarray(col_idx, dtype=np.int32)
    ew = np.ascontiguousarray(edge_w, dtype=np.float64)
    ep = np.ascontiguousarray(edge_p, dtype=np.float64)
    ia = np.ascontiguousarray(is_altruistic, dtype=np.int32)
    if force_ref or not CPP_AVAILABLE:
        return _ref.enumerate_cycles(n_nodes, rp, ci, ew, ep, ia, max_k, max_cycles)
    verts = np.empty((max_cycles, max_k), dtype=np.int32)
    lens = np.empty(max_cycles, dtype=np.int32)
    det_w = np.empty(max_cycles, dtype=np.float64)
    exp_w = np.empty(max_cycles, dtype=np.float64)
    n_found = _LIB.kep_enumerate_cycles(
        int(n_nodes), _i32p(rp), _i32p(ci), _f64p(ew), _f64p(ep), _i32p(ia),
        int(max_k), int(max_cycles), _i32p(verts), _i32p(lens), _f64p(det_w), _f64p(exp_w),
    )
    if n_found < 0:
        raise RuntimeError(f"kep_enumerate_cycles failed: {n_found}")
    return verts[:n_found].copy(), lens[:n_found].copy(), det_w[:n_found].copy(), exp_w[:n_found].copy()


def enumerate_chains(
    n_nodes: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    edge_w: np.ndarray,
    edge_p: np.ndarray,
    is_altruistic: np.ndarray,
    max_len: int = 4,
    max_chains: int = 100000,
    force_ref: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
    ci = np.ascontiguousarray(col_idx, dtype=np.int32)
    ew = np.ascontiguousarray(edge_w, dtype=np.float64)
    ep = np.ascontiguousarray(edge_p, dtype=np.float64)
    ia = np.ascontiguousarray(is_altruistic, dtype=np.int32)
    if force_ref or not CPP_AVAILABLE:
        return _ref.enumerate_chains(n_nodes, rp, ci, ew, ep, ia, max_len, max_chains)
    stride = max_len + 1
    verts = np.empty((max_chains, stride), dtype=np.int32)
    lens = np.empty(max_chains, dtype=np.int32)
    det_w = np.empty(max_chains, dtype=np.float64)
    exp_w = np.empty(max_chains, dtype=np.float64)
    n_found = _LIB.kep_enumerate_chains(
        int(n_nodes), _i32p(rp), _i32p(ci), _f64p(ew), _f64p(ep), _i32p(ia),
        int(max_len), int(max_chains), _i32p(verts), _i32p(lens), _f64p(det_w), _f64p(exp_w),
    )
    if n_found < 0:
        raise RuntimeError(f"kep_enumerate_chains failed: {n_found}")
    return verts[:n_found].copy(), lens[:n_found].copy(), det_w[:n_found].copy(), exp_w[:n_found].copy()


def solve_bnb_packing(
    n_nodes: int,
    item_verts: np.ndarray,
    item_lens: np.ndarray,
    item_vals: np.ndarray,
    node_limit: int = 2_000_000,
    force_ref: bool = False,
) -> Tuple[np.ndarray, float, bool, int]:
    iv = np.ascontiguousarray(item_verts, dtype=np.int32)
    il = np.ascontiguousarray(item_lens, dtype=np.int32)
    ivals = np.ascontiguousarray(item_vals, dtype=np.float64)
    n_items = il.size
    stride = iv.shape[1] if iv.ndim == 2 else 1
    if force_ref or not CPP_AVAILABLE:
        return _ref.solve_bnb_packing(n_nodes, iv, il, ivals, node_limit)
    out_sel = np.zeros(n_items, dtype=np.int32)
    opt_val = ctypes.c_double()
    is_opt = ctypes.c_int32()
    nodes_vis = ctypes.c_int64()
    rc = _LIB.kep_solve_bnb_packing(
        int(n_nodes), int(n_items), int(stride), _i32p(iv), _i32p(il), _f64p(ivals),
        int(node_limit), _i32p(out_sel), ctypes.byref(opt_val), ctypes.byref(is_opt), ctypes.byref(nodes_vis),
    )
    if rc != 0:
        raise RuntimeError(f"kep_solve_bnb_packing failed: {rc}")
    return out_sel, float(opt_val.value), bool(is_opt.value), int(nodes_vis.value)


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
    force_ref: bool = False,
) -> dict:
    rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
    ci = np.ascontiguousarray(col_idx, dtype=np.int32)
    ep = np.ascontiguousarray(edge_p, dtype=np.float64)
    hp = np.ascontiguousarray(is_high_pra, dtype=np.int32)
    cv = np.ascontiguousarray(cyc_verts, dtype=np.int32)
    cl = np.ascontiguousarray(cyc_lens, dtype=np.int32)
    chv = np.ascontiguousarray(ch_verts, dtype=np.int32)
    chl = np.ascontiguousarray(ch_lens, dtype=np.int32)
    if force_ref or not CPP_AVAILABLE:
        return _ref.simulate_execution(n_nodes, rp, ci, ep, hp, cv, cl, chv, chl, n_sims, seed)
    m_tx, m_hp, shat, m_dep = (ctypes.c_double() for _ in range(4))
    rc = _LIB.kep_simulate_execution(
        int(n_nodes), _i32p(rp), _i32p(ci), _f64p(ep), _i32p(hp),
        int(cl.size), int(cv.shape[1] if cv.ndim == 2 and cv.size > 0 else 1), _i32p(cv), _i32p(cl),
        int(chl.size), int(chv.shape[1] if chv.ndim == 2 and chv.size > 0 else 1), _i32p(chv), _i32p(chl),
        int(n_sims), int(seed), ctypes.byref(m_tx), ctypes.byref(m_hp), ctypes.byref(shat), ctypes.byref(m_dep),
    )
    if rc != 0:
        raise RuntimeError(f"kep_simulate_execution failed: {rc}")
    return {
        "mean_tx": float(m_tx.value),
        "mean_high_pra_tx": float(m_hp.value),
        "shatter_rate": float(shat.value),
        "mean_chain_depth": float(m_dep.value),
    }
