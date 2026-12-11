"""Report figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"bx": "#2a6fdb", "by": "#d9822b", "bz": "#2e9e6a"}


def plot_report(rep, cfg, out_dir) -> list[Path]:
    out_dir = Path(out_dir)
    paths = [_profiles(rep, cfg, out_dir / "field_profiles.png"), _diagnostics(rep, out_dir / "diagnostics.png")]
    if rep.systematics is not None:
        paths.append(_budget(rep, out_dir / "error_budget.png"))
    return paths


def _profiles(rep, cfg, path):
    fit = rep.fit
    n = len(fit.datasets)
    fig, axes = plt.subplots(2, n, figsize=(6.2 * n, 6.4), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1.3]})
    for j, ds in enumerate(fit.datasets):
        d = ds.data
        s = d["s_mm"].to_numpy()
        ss = np.linspace(s.min(), s.max(), 400)
        pred = fit.model_for(ds.name).predict(ds.system, ss)
        design = cfg.nominal.predict(ds.system, ss)
        ax, axr = axes[0, j], axes[1, j]
        for k, c in enumerate(("bx", "by", "bz")):
            col = COLORS[c]
            ax.errorbar(s, d[c], yerr=d["e" + c[1]], fmt="o", ms=3, color=col, label=f"{c[1].upper()} measured")
            ax.plot(ss, pred[:, k], color=col, lw=1.3)
            ax.plot(ss, design[:, k], color=col, lw=1, ls="--", alpha=0.6)
            sig = fit.sigma_eff[ds.name][:, k]
            axr.plot(s, fit.residuals[ds.name][:, k] / sig, "o", ms=3, color=col)
        ax.set_title(f"{ds.name}: data, fit (solid), design model (dashed)", fontsize=10)
        ax.set_ylabel("field in sensor frame (uT)")
        axr.axhline(0, color="k", lw=0.6)
        axr.axhspan(-1, 1, color="0.9", zorder=0)
        axr.set_ylabel("residual / sigma")
        axr.set_xlabel("stage position (mm)")
        if j == 0:
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"Joint fit: chi2/dof = {fit.chi2_red:.2f} ({fit.dof} dof)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _diagnostics(rep, path):
    df = rep.corrected
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    t = df["t_s"].to_numpy() / 60
    order = np.argsort(t)
    is_ref = (df["kind"] == "reference").to_numpy()
    for k, c in enumerate(("bx", "by", "bz")):
        axes[0].plot(t[order], rep.drift[order, k], color=COLORS[c], lw=1, label=f"{c[1].upper()}")
        axes[0].plot(t[is_ref], rep.drift[is_ref, k], "o", ms=3, color=COLORS[c])
    axes[0].set(xlabel="time (min)", ylabel="drift removed (uT)",
                title="Drift: reference revisits (dots) and interpolation")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(t[order], df["temp_c"].to_numpy()[order], color="#b03a2e", drawstyle="steps-post")
    axes[1].set(xlabel="time (min)", ylabel="probe temperature (degC)", title="Temperature")
    corr = rep.fit.corr
    im = axes[2].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [n.replace(":", "\n") for n in rep.fit.names]
    axes[2].set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
    axes[2].set_yticks(range(len(labels)), labels, fontsize=6)
    axes[2].set_title("Parameter correlations")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _budget(rep, path):
    sb = rep.systematics
    geo = [n for n in rep.fit.names if ":" not in n]
    rows = [r for r in sb.index if r not in ("total systematic", "statistical")]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    stat = sb.loc["statistical", geo].to_numpy()
    width = 0.8 / (len(rows) + 1)
    x = np.arange(len(geo))
    ax.bar(x - 0.4 + width / 2, np.ones_like(stat), width, label="statistical", color="0.3")
    for i, r in enumerate(rows):
        ax.bar(x - 0.4 + width * (i + 1.5), np.abs(sb.loc[r, geo].to_numpy()) / stat, width, label=r.split(" (")[0])
    ax.set_yscale("log")
    ax.set_xticks(x, geo, rotation=20)
    ax.set_ylabel("|shift| / statistical error")
    ax.set_title("Systematic error budget (geometry parameters)")
    ax.legend(fontsize=7, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
