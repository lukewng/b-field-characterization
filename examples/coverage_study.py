"""Monte-Carlo backtest of the whole pipeline.

Runs N independent simulated campaigns (new noise, calibration and drift each time), analyses
each exactly as real data would be analysed, and compares the fitted values with the known
truth.  If the quoted uncertainties are honest, the pulls (fit - truth) / total_error have unit
standard deviation and ~68% of them lie within +-1.

    python examples/coverage_study.py --runs 30
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from coldions.config import load_config  # noqa: E402
from coldions.pipeline import analyze  # noqa: E402
from coldions.simulate import run_simulated_campaign  # noqa: E402

HERE = Path(__file__).parent


def truth_values(cfg) -> dict:
    tp = cfg.simulation["true_probe"]
    cur = cfg.simulation["true_currents"]
    t = {k: tp.get(k, 0.0) for k in ("x0_mm", "y0_mm", "z0_mm", "tilt_x", "tilt_y", "rot_a", "rot_b")}
    for p in cfg.differential:
        t[f"{p.name}:gain"] = tp.get("gain", 1.0) * cur[p.mode] / cfg.coil.current_a
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--config", default=str(HERE / "rig.toml"))
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    truth = truth_values(cfg)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(a.runs):
            out, cal, _ = run_simulated_campaign(cfg, Path(tmp) / f"run{i}", seed=1000 + i)
            rep = analyze(out, cfg, cal, make_plots=False)
            tab = rep.fit.table().set_index("parameter")
            syst = rep.systematics.loc["total systematic"]
            for name, t in truth.items():
                stat, sys_ = tab.loc[name, "stderr"], syst[name]
                rows.append(dict(run=i, parameter=name, truth=t, value=tab.loc[name, "value"], stat=stat, syst=sys_,
                                 pull_stat=(tab.loc[name, "value"] - t) / stat,
                                 pull_total=(tab.loc[name, "value"] - t) / np.hypot(stat, sys_),
                                 chi2_red=rep.fit.chi2_red))
            print(f"run {i + 1}/{a.runs}: chi2/dof = {rep.fit.chi2_red:.3f}")
    df = pd.DataFrame(rows)
    out_dir = Path(a.out)
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "coverage_runs.csv", index=False)
    summary = df.groupby("parameter", sort=False).agg(
        truth=("truth", "first"), stat_err=("stat", "median"),
        syst_err=("syst", "median"), pull_total_mean=("pull_total", "mean"), pull_total_std=("pull_total", "std"),
        within_1sigma=("pull_total", lambda p: float(np.mean(np.abs(p) < 1))),
        within_2sigma=("pull_total", lambda p: float(np.mean(np.abs(p) < 2))),
        pull_stat_std=("pull_stat", "std"))
    summary.insert(1, "mean_bias", (df["value"] - df["truth"]).groupby(df["parameter"], sort=False).mean())
    summary.to_csv(out_dir / "coverage_summary.csv")
    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 160):
        print(summary)
    print(f"chi2/dof over runs: mean {df.groupby('run')['chi2_red'].first().mean():.3f}")

    names = list(truth)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for j, n in enumerate(names):
        p = df[df.parameter == n]["pull_total"].to_numpy()
        jitter = np.random.default_rng(j).uniform(-0.15, 0.15, len(p))
        axes[0].plot(np.full_like(p, j) + jitter, p, "o", ms=3, alpha=0.6)
    axes[0].axhspan(-1, 1, color="0.88", zorder=0)
    axes[0].axhspan(-2, 2, color="0.95", zorder=0)
    axes[0].set_xticks(range(len(names)), names, rotation=30, fontsize=8)
    axes[0].set_ylabel("(fit - truth) / total error")
    axes[0].set_title(f"Pulls over {a.runs} simulated campaigns")
    allp = df["pull_total"].to_numpy()
    x = np.linspace(-4, 4, 200)
    axes[1].hist(allp, bins=np.linspace(-4, 4, 33), density=True, color="#2a6fdb", alpha=0.7, label="all parameters")
    axes[1].plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), "k", label="unit normal")
    axes[1].set_xlabel("pull")
    axes[1].legend(frameon=False)
    axes[1].set_title(f"Pull distribution: std = {allp.std():.2f}, |pull|<1: {np.mean(np.abs(allp) < 1):.0%}")
    fig.tight_layout()
    fig.savefig(out_dir / "coverage.png", dpi=150)
    print(f"wrote {out_dir / 'coverage.png'}")


if __name__ == "__main__":
    main()
