"""PyTorch calibrated pairwise crossmatch-success risk predictor (with Platt/temperature scaling)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((np.asarray(probs) - np.asarray(labels)) ** 2))


def fit_logistic_baseline(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression baseline via SciPy L-BFGS-B."""
    n, d = x_tr.shape

    def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = params[:d], params[d]
        z = np.clip(x_tr @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.mean(y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12))) + 1e-3 * float(np.dot(w, w))
        diff = (p - y_tr) / n
        grad_w = x_tr.T @ diff + 2e-3 * w
        grad_b = float(np.sum(diff))
        return loss, np.append(grad_w, grad_b)

    res = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d])


def predict_logistic(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -20.0, 20.0)))


def fit_torch_risk_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = 90,
    lr: float = 1.5e-2,
    seed: int = 0,
) -> dict:
    """Train PyTorch 2-layer crossmatch-risk MLP + temperature-scaling calibration on holdout split."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, d = x_tr.shape
    perm = rng.permutation(n)
    n_val = max(40, int(0.2 * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    mu = x_tr[tr_idx].mean(axis=0)
    sd = x_tr[tr_idx].std(axis=0) + 1e-6
    xn = (x_tr - mu) / sd

    x_t = torch.tensor(xn[tr_idx], dtype=torch.float32)
    y_t = torch.tensor(y_tr[tr_idx], dtype=torch.float32)
    x_v = torch.tensor(xn[val_idx], dtype=torch.float32)
    y_v = torch.tensor(y_tr[val_idx], dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(d, 32),
        nn.ReLU(),
        nn.Dropout(0.10),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    bce = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = bce(model(x_t).squeeze(-1), y_t)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(bce(model(x_v).squeeze(-1), y_v).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(x_v).squeeze(-1).numpy().astype(np.float64)

    # Temperature scaling T > 0 on validation logits (Guo et al. 2017)
    yv_np = y_tr[val_idx].astype(np.float64)

    def nll_temp(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        p = 1.0 / (1.0 + np.exp(-np.clip(val_logits / t, -20.0, 20.0)))
        return -float(np.mean(yv_np * np.log(p + 1e-12) + (1.0 - yv_np) * np.log(1.0 - p + 1e-12)))

    res_t = minimize(nll_temp, np.array([0.0]), method="Nelder-Mead")
    temp = float(np.clip(np.exp(res_t.x[0]), 0.25, 4.0))

    def predict_fn(x_new: np.ndarray, calibrated: bool = True) -> np.ndarray:
        x_sc = torch.tensor((x_new - mu) / sd, dtype=torch.float32)
        with torch.no_grad():
            logits = model(x_sc).squeeze(-1).numpy().astype(np.float64)
        if calibrated:
            logits = logits / temp
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0))), 0.05, 0.98)

    return {"predict": predict_fn, "temperature": temp, "best_val_bce": best_loss}
