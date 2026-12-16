"""Render the README figures from the model store (finai/store/*.parquet).

    python -m scripts.make_figures

Writes PNGs to docs/figures/. Build the store first with
`python -m finai.pipeline.run_pipeline`.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
STORE = ROOT / "finai" / "store"
FACTOR, DATE = "CNH_ATM_PC1", "2025-12-16"
ACCENT, DARK, TEAL, AMBER, GRID = "#E60000", "#2E2E2E", "#8E8D83", "#5A5D5C", "#D9D9D9"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.edgecolor": "#8A8A8A", "axes.labelcolor": DARK,
    "xtick.color": DARK, "ytick.color": DARK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "figure.dpi": 100, "savefig.dpi": 160,
})


def forecast_figure():
    d = pd.read_parquet(STORE / "daily_outputs.parquet")
    d = d[d.factor == FACTOR].assign(date=lambda x: pd.to_datetime(x.date)).set_index("date")
    d = d.dropna(subset=["rv_forecast_harx"])
    sm = d[["rv_realized", "rv_forecast_harx", "rv_forecast_gbm"]].rolling(21).mean().dropna()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(sm.index, sm.rv_realized, color=DARK, lw=1.4, label="Realized")
    ax.plot(sm.index, sm.rv_forecast_harx, color=ACCENT, lw=1.2, label="HAR-X forecast")
    ax.plot(sm.index, sm.rv_forecast_gbm, color=TEAL, lw=1.2, label="GBM forecast")
    ax.set_title(f"{FACTOR}: out-of-sample realized vs forecast RV (21-day mean)", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "forecast.png")
    plt.close(fig)


def league_figure():
    e = pd.read_parquet(STORE / "model_eval.parquet")
    e = e[e.factor == FACTOR].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, title, asc in [
        (axes[0], "Corr_week", "Weekly correlation with realized RV (higher is better)", True),
        (axes[1], "QLIKE_daily", "Daily QLIKE loss (lower is better)", False),
    ]:
        s = e[col].dropna().sort_values(ascending=asc)
        colors = [ACCENT if m == "HAR-X" else TEAL if m == "GBM" else GRID for m in s.index]
        ax.barh(s.index, s.values, color=colors)
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", visible=False)
        for i, v in enumerate(s.values):
            ax.text(max(v, 0), i, f" {v:.2f}", va="center", ha="left", fontsize=8)
    fig.suptitle(f"{FACTOR}: out-of-sample league table (n = {int(e.n_oos.iloc[0])} days)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "league_table.png")
    plt.close(fig)


def shap_figure(client):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, model in zip(axes, ["HAR-X", "GBM"]):
        r = client.get("/api/shap", params={"factor": FACTOR, "date": DATE, "model": model, "k": 6}).json()
        dr = pd.DataFrame(r["drivers"]).iloc[::-1]
        ax.barh(dr.feature, dr.shap_value, color=[ACCENT if v > 0 else AMBER for v in dr.shap_value])
        ax.axvline(0, color=DARK, lw=0.8)
        ax.set_title(model, loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(f"What drove {FACTOR} on {DATE}: SHAP contributions to log RV", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "shap_drivers.png")
    plt.close(fig)


def attribution_figure(client):
    r = client.get("/api/shap/timeseries", params={"factor": FACTOR, "model": "HAR-X", "top_k": 6, "freq": "M"}).json()
    rows = [{"period": s["period"], **s["values"]} for s in r["series"]]
    df = pd.DataFrame(rows).set_index("period").fillna(0)[r["features"]]
    df.index = pd.PeriodIndex(df.index, freq="M").to_timestamp()
    palette = [ACCENT, "#FF8A8A", "#8E8D83", "#5A5D5C", "#F2C4C4", "#BCBAB6", "#E3E3E3"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    pos = neg = pd.Series(0.0, index=df.index)
    for i, c in enumerate(df.columns):
        v = df[c]
        ax.bar(df.index, v.clip(lower=0), 25, bottom=pos, color=palette[i % len(palette)], label=c)
        ax.bar(df.index, v.clip(upper=0), 25, bottom=neg, color=palette[i % len(palette)])
        pos, neg = pos + v.clip(lower=0), neg + v.clip(upper=0)
    ax.axhline(0, color=DARK, lw=0.8)
    ax.set_title(f"{FACTOR}: monthly mean SHAP contribution of macro drivers (HAR-X)", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(OUT / "attribution.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    client = TestClient(app)
    forecast_figure()
    league_figure()
    shap_figure(client)
    attribution_figure(client)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
