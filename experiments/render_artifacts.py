"""Render 6 publication-quality PNG figures and lightweight Plotly CDN dashboard (< 300 KB)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL = {
    "navy": "#0F172A", "blue": "#2563EB", "teal": "#0D9488",
    "amber": "#D97706", "red": "#DC2626", "purple": "#7C3AED", "gray": "#64748B",
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#F8FAFC", "axes.edgecolor": "#CBD5E1",
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.7, "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": True,
    "legend.facecolor": "white", "legend.edgecolor": "#CBD5E1", "legend.fontsize": 8,
    "savefig.dpi": 220, "savefig.bbox": "tight",
})


def make_fig1(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "main_benchmark.csv").sort_values("exp_tx_mean", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    y = np.arange(len(df))
    cols = [PAL["teal"] if fa else PAL["red"] for fa in df["failure_aware"]]
    axes[0].barh(y, df["exp_tx_mean"], xerr=df["exp_tx_ci95"], color=cols, height=0.62, capsize=3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["policy"])
    axes[0].set_xlabel("Expected Realized Transplants ±95% CI")
    axes[0].set_title("A. Realized Transplants (Teal=Failure-Aware, Red=Det)")

    axes[1].barh(y - 0.16, df["planned_tx_mean"], height=0.32, color=PAL["gray"], alpha=0.6, label="Planned")
    axes[1].barh(y + 0.16, df["exp_tx_mean"], height=0.32, color=cols, label="Expected Realized")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(df))
    axes[1].set_xlabel("Transplants per Clearing Run")
    axes[1].set_title("B. Planning Illusion: Planned vs Realized Transplants")
    axes[1].legend(loc="lower right")
    fig.suptitle("Kidney Exchange Clearinghouse Policy Benchmark (N=52 pairs + 3 NDDs)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig1_main_benchmark.png")
    plt.close(fig)


def make_fig2(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "failure_sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    styles = [
        ("Det 2-Cycles", PAL["gray"], "o", "--"),
        ("Det Cycles+Chains (k≤3,L≤4)", PAL["red"], "s", "-"),
        ("FA Cycles+Chains (k≤3,L≤4)", PAL["teal"], "^", "-"),
    ]
    for name, col, mk, ls in styles:
        sub = df[df["policy"] == name].sort_values("base_fail_rate")
        axes[0].errorbar(sub["base_fail_rate"] * 100, sub["exp_tx_mean"], yerr=sub["exp_tx_ci95"], color=col, marker=mk, ls=ls, lw=2.0, capsize=3, label=name)
        axes[1].plot(sub["base_fail_rate"] * 100, sub["shatter_rate_mean"] * 100, color=col, marker=mk, ls=ls, lw=2.0, label=name)
    axes[0].set_xlabel("Base Crossmatch Failure Rate (%)")
    axes[0].set_ylabel("Expected Realized Transplants")
    axes[0].set_title("A. Long-Cycle/Chain Collapse Under High Failure")
    axes[0].legend(loc="best")
    axes[1].set_xlabel("Base Crossmatch Failure Rate (%)")
    axes[1].set_ylabel("Cycle Shatter Rate (%)")
    axes[1].set_title("B. Cycle Execution Shatter Rate vs Failure Stress")
    axes[1].legend(loc="upper left")
    fig.suptitle("Crossmatch Failure Stress Test: Deterministic vs Failure-Aware Packing", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig2_failure_sweep.png")
    plt.close(fig)


def make_fig3(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "dynamic_batching.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    for i, reg in enumerate(["Low Attrition (2%/epoch)", "High Attrition (12%/epoch)"]):
        sub_r = df[df["regime"] == reg]
        for pol, col, mk in [("Deterministic", PAL["red"], "s"), ("Failure-Aware", PAL["teal"], "^")]:
            s = sub_r[sub_r["policy"] == pol].sort_values("batch_interval")
            axes[i].errorbar(s["batch_interval"], s["match_rate_mean"] * 100, yerr=s["match_rate_ci95"] * 100, color=col, marker=mk, lw=2.0, capsize=3, label=pol)
        axes[i].set_xticks([1, 2, 4, 6])
        axes[i].set_xlabel("Batching Interval b (epochs)")
        axes[i].set_ylabel("Cumulative Match Rate (%)")
        axes[i].set_title(f"{'A' if i == 0 else 'B'}. {reg}")
        axes[i].legend(loc="best")
    fig.suptitle("Dynamic Pool Clearing (T=24 epochs): Waiting-for-Thickness Attrition Trap", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig3_dynamic_batching.png")
    plt.close(fig)


def make_fig4(r: Path, out: Path) -> None:
    fair = pd.read_csv(r / "fairness_frontier.csv").sort_values("high_pra_weight")
    ic = pd.read_csv(r / "hospital_ic.csv").sort_values("internal_bonus")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))

    axes[0].plot(fair["exp_hp_tx_mean"], fair["exp_tx_mean"], color=PAL["purple"], marker="o", lw=2.1)
    for row in fair.itertuples():
        axes[0].annotate(f"w={row.high_pra_weight:g}", (row.exp_hp_tx_mean, row.exp_tx_mean), xytext=(5, 4), textcoords="offset points", fontsize=8)
    axes[0].set_xlabel("Expected High-PRA (≥80%) Transplants")
    axes[0].set_ylabel("Total Expected Transplants")
    axes[0].set_title("A. Fairness-Efficiency Pareto Frontier (Price of Fairness)")

    x = np.arange(len(ic))
    axes[1].bar(x - 0.18, ic["profitable_hiding_rate"] * 100, width=0.35, color=PAL["red"], label="% Instances H0 Gains by Hiding")
    ax2 = axes[1].twinx()
    ax2.plot(x + 0.18, ic["social_welfare_loss_mean"], color=PAL["blue"], marker="D", lw=2.0, label="Social Welfare Loss (tx)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"b={b:.2f}" for b in ic["internal_bonus"]])
    axes[1].set_xlabel("Internal Hospital IC Bonus")
    axes[1].set_ylabel("Profitable Hiding Rate (%)", color=PAL["red"])
    ax2.set_ylabel("Social Welfare Loss (Expected Tx)", color=PAL["blue"])
    axes[1].set_title("B. Hospital Strategic Hiding vs IC-Bonus Mechanism")
    fig.suptitle("Equity & Mechanism Design: High-PRA Access and Hospital Incentive Compatibility", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig4_fairness_and_ic.png")
    plt.close(fig)


def make_fig5(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "ml_risk_benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    ms = [
        ("Naive Det (p=1)", PAL["gray"], "o", "--"),
        ("Constant Mean Prob", PAL["amber"], "s", "-."),
        ("Logistic Regression", PAL["blue"], "^", "-"),
        ("PyTorch MLP (uncal)", PAL["red"], "D", "-"),
        ("PyTorch MLP (calibrated)", PAL["teal"], "*", "-"),
    ]
    ns = sorted(df["n_hist"].unique())
    for m, col, mk, ls in ms:
        s = df[df["method"] == m].sort_values("n_hist")
        axes[0].errorbar(s["n_hist"], s["pct_oracle_mean"], yerr=s["pct_oracle_ci95"], color=col, marker=mk, ls=ls, lw=1.9, capsize=3, label=m)
        axes[1].plot(s["n_hist"], s["ece_mean"], color=col, marker=mk, ls=ls, lw=1.9, label=m)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([f"{int(v):,}" for v in ns])
        ax.minorticks_off()
        ax.set_xlabel("Historical Crossmatch Training Edges N (log)")
    axes[0].axhline(100.0, color=PAL["navy"], ls=":", lw=1.0)
    axes[0].set_ylabel("% of Oracle Expected Transplants")
    axes[0].set_title("A. Downstream Estimate-then-Optimize Efficiency")
    axes[0].legend(loc="lower right", fontsize=7.5)
    axes[1].set_ylabel("Expected Calibration Error (ECE)")
    axes[1].set_title("B. Probability Calibration (Temperature Scaling)")
    axes[1].legend(loc="upper right", fontsize=7.5)
    fig.suptitle("PyTorch Pairwise Crossmatch-Risk Estimation & Calibration Impact", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig5_ml_risk_calibration.png")
    plt.close(fig)


def make_fig6(r: Path, out: Path) -> None:
    bm = pd.read_csv(r / "cpp_benchmark.csv")
    peak = bm.sort_values("size").groupby("kernel", as_index=False).last()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

    y = np.arange(len(peak))
    bars = axes[0].barh(y, peak["speedup"], color=PAL["teal"], height=0.56)
    for b, sp in zip(bars, peak["speedup"]):
        axes[0].text(sp * 1.05, b.get_y() + b.get_height() / 2.0, f"{sp:.1f}×", va="center", fontweight="bold", fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r.kernel}\n(size={int(r.size):,})" for r in peak.itertuples()], fontsize=8.5)
    axes[0].set_xscale("log")
    axes[0].set_xlim(1.0, max(peak["speedup"]) * 2.8)
    axes[0].set_xlabel("Speedup: Native C++17 vs Pure Python (×, log)")
    axes[0].set_title("A. Native C++17 Kernel Speedup")

    cyc = bm[bm["kernel"] == "Cycle Enumeration (k≤3)"].sort_values("size")
    axes[1].semilogy(cyc["size"], cyc["python_ms"], color=PAL["red"], marker="s", lw=2.0, label="Pure Python")
    axes[1].semilogy(cyc["size"], cyc["cpp_ms"], color=PAL["teal"], marker="^", lw=2.0, label="Native C++17")
    axes[1].set_xlabel("Pool Size (Incompatible Pairs N)")
    axes[1].set_ylabel("Cycle Enumeration Wall-Time (ms, log)")
    axes[1].set_title("B. Cycle Enumeration Scaling (k≤3)")
    axes[1].legend(loc="upper left")

    fig.subplots_adjust(wspace=0.32)
    fig.suptitle("Native C++17 Systems Performance vs Pure-Python Mirror", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig6_cpp_scaling.png")
    plt.close(fig)


def make_dashboard(r: Path, dash_path: Path) -> None:
    dash_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((r / "summary.json").read_text(encoding="utf-8"))
    mb = pd.read_csv(r / "main_benchmark.csv")
    fs = pd.read_csv(r / "failure_sweep.csv")
    db = pd.read_csv(r / "dynamic_batching.csv")
    ff = pd.read_csv(r / "fairness_frontier.csv")
    ic = pd.read_csv(r / "hospital_ic.csv")
    ml = pd.read_csv(r / "ml_risk_benchmark.csv")
    bm = pd.read_csv(r / "cpp_benchmark.csv").sort_values("size").groupby("kernel", as_index=False).last()

    payload = {
        "mb": mb[["policy", "exp_tx_mean", "exp_tx_ci95", "planned_tx_mean", "failure_aware"]].round(3).to_dict(orient="records"),
        "fs": fs[["base_fail_rate", "policy", "exp_tx_mean", "shatter_rate_mean"]].round(4).to_dict(orient="records"),
        "db": db[["regime", "batch_interval", "policy", "match_rate_mean"]].round(4).to_dict(orient="records"),
        "ff": ff[["high_pra_weight", "exp_hp_tx_mean", "exp_tx_mean", "price_of_fairness_mean"]].round(4).to_dict(orient="records"),
        "ic": ic[["internal_bonus", "profitable_hiding_rate", "social_welfare_loss_mean"]].round(4).to_dict(orient="records"),
        "ml": ml[["n_hist", "method", "pct_oracle_mean", "ece_mean"]].round(4).to_dict(orient="records"),
        "bm": bm[["kernel", "size", "speedup", "cpp_ms", "python_ms"]].round(3).to_dict(orient="records"),
    }

    best_row = mb.loc[mb["exp_tx_mean"].idxmax()]
    ic0 = ic[ic["internal_bonus"] == 0.0].iloc[0]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>kidney-exchange-clearing-opt — Interactive Analytics Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; --accent:#14b8a6; --blue:#38bdf8; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:20px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:14px; }}
  h1 {{ font-size:1.45rem; color:#f8fafc; }}
  .sub {{ color:var(--muted); font-size:0.86rem; margin-top:4px; }}
  .badge {{ background:#0f2942; color:var(--blue); border:1px solid #1e3a5f; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:0.74rem; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:1.3rem; font-weight:700; color:#f8fafc; margin-top:3px; }}
  .kpi .hint {{ font-size:0.74rem; color:var(--accent); margin-top:2px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .plot {{ width:100%; height:335px; }}
  footer {{ margin-top:18px; color:var(--muted); font-size:0.78rem; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>kidney-exchange-clearing-opt</h1>
      <div class="sub">Failure-Aware Dynamic Kidney Exchange Clearinghouse, C++17 Exact Packing &amp; PyTorch Calibrated Risk | Author: Nguyen Viet Truong Toan (HUIT)</div>
    </div>
    <span class="badge">Backend: {meta['backend'].upper()} &bull; {meta['n_seeds']} seeds &bull; {meta['elapsed_seconds']:.1f}s</span>
  </header>
  <section class="kpis">
    <div class="kpi"><div class="lbl">Best Policy Exp Tx</div><div class="val">{best_row['exp_tx_mean']:.2f}</div><div class="hint">{best_row['policy']}</div></div>
    <div class="kpi"><div class="lbl">Naive Hiding Rate</div><div class="val">{ic0['profitable_hiding_rate']*100:.1f}%</div><div class="hint">Hub hospital H0 (bonus=0)</div></div>
    <div class="kpi"><div class="lbl">Peak C++17 Speedup</div><div class="val">{meta['exp6']['max_speedup']:.1f}&times;</div><div class="hint">vs Pure-Python mirror</div></div>
    <div class="kpi"><div class="lbl">Run Mode</div><div class="val">{meta['mode'].upper()}</div><div class="hint">HiGHS ILP + C++17 BnB</div></div>
  </section>
  <section class="grid">
    <div class="card"><div id="p1" class="plot"></div></div>
    <div class="card"><div id="p2" class="plot"></div></div>
    <div class="card"><div id="p3" class="plot"></div></div>
    <div class="card"><div id="p4" class="plot"></div></div>
    <div class="card"><div id="p5" class="plot"></div></div>
    <div class="card"><div id="p6" class="plot"></div></div>
  </section>
  <footer>All metrics sourced from real C++17/HiGHS/PyTorch experiment CSVs &bull; Plotly CDN (&lt; 300 KB).</footer>
</div>
<script>
const D = {json.dumps(payload, separators=(',', ':'))};
const L = (t, x, y) => ({{ title:{{text:t,font:{{color:'#f1f5f9',size:13}}}}, paper_bgcolor:'#111827', plot_bgcolor:'#0f172a', font:{{color:'#cbd5e1',size:11}}, margin:{{l:58,r:20,t:42,b:46}}, xaxis:{{title:x,gridcolor:'#1e293b'}}, yaxis:{{title:y,gridcolor:'#1e293b'}}, legend:{{bgcolor:'rgba(17,24,39,0.75)',font:{{size:10}}}} }});
const C = {{ responsive:true, displayModeBar:false }};

Plotly.newPlot('p1', [{{ type:'bar', orientation:'h', y:D.mb.map(r=>r.policy), x:D.mb.map(r=>r.exp_tx_mean), error_x:{{type:'data',array:D.mb.map(r=>r.exp_tx_ci95),color:'#e2e8f0'}}, marker:{{color:D.mb.map(r=>r.failure_aware?'#14b8a6':'#f87171')}} }}], Object.assign(L('Expected Realized Transplants (±95% CI)','Expected Transplants',''),{{margin:{{l:160,r:20,t:42,b:44}}}}), C);

const fp = ['Det 2-Cycles','Det Cycles+Chains (k≤3,L≤4)','FA Cycles+Chains (k≤3,L≤4)'];
const fc = ['#94a3b8','#f87171','#14b8a6'];
Plotly.newPlot('p2', fp.map((p,i)=>{{ const s=D.fs.filter(r=>r.policy===p); return {{type:'scatter',mode:'lines+markers',name:p,x:s.map(r=>r.base_fail_rate*100),y:s.map(r=>r.exp_tx_mean),line:{{color:fc[i],width:2}}}}; }}), L('Long-Cycle/Chain Collapse vs Failure Rate','Failure Rate (%)','Expected Transplants'), C);

const d1 = D.db.filter(r=>r.regime.includes('High') && r.policy==='Failure-Aware');
const d2 = D.db.filter(r=>r.regime.includes('Low') && r.policy==='Failure-Aware');
Plotly.newPlot('p3', [
  {{type:'scatter',mode:'lines+markers',name:'Low Attrition (2%)',x:d2.map(r=>r.batch_interval),y:d2.map(r=>r.match_rate_mean*100),line:{{color:'#38bdf8',width:2}}}},
  {{type:'scatter',mode:'lines+markers',name:'High Attrition (12%)',x:d1.map(r=>r.batch_interval),y:d1.map(r=>r.match_rate_mean*100),line:{{color:'#f87171',width:2}}}}
], L('Dynamic Batching Attrition Trap (FA Policy)','Batch Interval b (epochs)','Match Rate (%)'), C);

Plotly.newPlot('p4', [{{type:'scatter',mode:'lines+markers+text',x:D.ff.map(r=>r.exp_hp_tx_mean),y:D.ff.map(r=>r.exp_tx_mean),text:D.ff.map(r=>'w='+r.high_pra_weight),textposition:'top center',line:{{color:'#a78bfa',width:2}}}}], L('Fairness-Efficiency Frontier (Price of Fairness)','High-PRA Expected Tx','Total Expected Tx'), C);

const ms = ['Naive Det (p=1)','Logistic Regression','PyTorch MLP (uncal)','PyTorch MLP (calibrated)'];
const mc = ['#94a3b8','#38bdf8','#f87171','#14b8a6'];
Plotly.newPlot('p5', ms.map((m,i)=>{{ const s=D.ml.filter(r=>r.method===m); return {{type:'scatter',mode:'lines+markers',name:m,x:s.map(r=>r.n_hist),y:s.map(r=>r.pct_oracle_mean),line:{{color:mc[i],width:2}}}}; }}), Object.assign(L('Estimate-then-Optimize (% of Oracle)','Training Edges N (log)','% Oracle'),{{xaxis:{{type:'log',gridcolor:'#1e293b',title:'Training Edges N (log)'}}}}), C);

Plotly.newPlot('p6', [{{type:'bar',orientation:'h',y:D.bm.map(r=>r.kernel),x:D.bm.map(r=>r.speedup),text:D.bm.map(r=>r.speedup.toFixed(1)+'×'),textposition:'outside',marker:{{color:'#14b8a6'}}}}], Object.assign(L('Native C++17 vs Pure Python Speedup','Speedup (log)',''),{{xaxis:{{type:'log',gridcolor:'#1e293b',title:'Speedup (×)'}},margin:{{l:155,r:45,t:42,b:44}}}}), C);
</script>
</body>
</html>
"""
    dash_path.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {dash_path} ({dash_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=str, default="reports")
    parser.add_argument("--dashboard", type=str, default="dashboard/index.html")
    args = parser.parse_args()
    rep = Path(args.reports)
    fdir = rep / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    make_fig1(rep, fdir)
    make_fig2(rep, fdir)
    make_fig3(rep, fdir)
    make_fig4(rep, fdir)
    make_fig5(rep, fdir)
    make_fig6(rep, fdir)
    if args.reports == "reports":
        make_dashboard(rep, Path(args.dashboard))
    print(f"Rendered 6 PNG figures to {fdir}")


if __name__ == "__main__":
    main()
