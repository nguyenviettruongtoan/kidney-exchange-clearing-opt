"""Artifact integrity checks for reports, figures, and Plotly dashboard budget."""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


@pytest.mark.skipif(not (REPORTS / "summary.json").exists(), reason="Full artifacts not generated yet")
def test_reports_figures_and_dashboard():
    meta = json.loads((REPORTS / "summary.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "full"
    for name in [
        "main_benchmark.csv",
        "failure_sweep.csv",
        "dynamic_batching.csv",
        "fairness_frontier.csv",
        "hospital_ic.csv",
        "ml_risk_benchmark.csv",
        "cpp_benchmark.csv",
    ]:
        p = REPORTS / name
        assert p.exists(), f"Missing {p}"
        assert len(pd.read_csv(p)) > 0

    figs = sorted((REPORTS / "figures").glob("*.png"))
    assert len(figs) >= 6
    for f in figs:
        assert f.stat().st_size > 20_000

    dash = ROOT / "dashboard" / "index.html"
    assert dash.exists()
    assert dash.stat().st_size < 300_000
    assert "cdn.plot.ly" in dash.read_text(encoding="utf-8")
