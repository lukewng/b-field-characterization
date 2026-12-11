"""Synchronised position scans: move -> settle -> acquire a burst -> record.

Design choices that matter for a field map at the 0.1 uT level:

* **Order** - points can be visited sequentially, in a seeded random order, or interleaved
  (0, N/2, 1, N/2+1, ...).  Non-sequential orders decorrelate slow drift from position,
  so drift shows up as noise instead of a spurious gradient.
* **Reference revisits** - every ``reference_every`` points the stage returns to a fixed
  reference position.  Those readings track drift (lab field, temperature) in time, and
  :func:`correct_drift` removes it.
* **Bidirectional passes** - forward and reverse passes expose residual backlash.
* **Single-direction approach** - handled by the stage driver.
"""
from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__

log = logging.getLogger(__name__)


@dataclass
class ScanPlan:
    start_mm: float = 0.0
    stop_mm: float = 25.0
    step_mm: float = 0.5
    n_samples: int = 50
    settle_s: float = 0.5
    order: str = "interleaved"          # sequential | random | interleaved
    passes: int = 2
    bidirectional: bool = True
    reference_mm: float | None = 12.5
    reference_every: int = 10
    states: tuple = ()                  # coil states measured at every point, e.g. ("H+", "H-")
    seed: int = 0
    notes: str = ""

    def positions(self) -> np.ndarray:
        if self.step_mm <= 0:
            raise ValueError("step_mm must be positive")
        if self.stop_mm < self.start_mm:
            raise ValueError("stop_mm must be >= start_mm")
        n = int(round((self.stop_mm - self.start_mm) / self.step_mm))
        pos = self.start_mm + np.arange(n + 1) * self.step_mm
        return np.minimum(pos, self.stop_mm)

    def sequence(self) -> list[tuple[str, float, int]]:
        """List of (kind, target_mm, pass_index) with kind in {"point", "reference"}."""
        base = self.positions()
        rng = np.random.default_rng(self.seed)
        seq: list[tuple[str, float, int]] = []
        count = 0
        for p in range(self.passes):
            if self.order == "sequential":
                pts = base.copy()
            elif self.order == "random":
                pts = rng.permutation(base)
            elif self.order == "interleaved":
                half = (len(base) + 1) // 2
                pts = np.empty_like(base)
                pts[0::2], pts[1::2] = base[:half], base[half:]
            else:
                raise ValueError(f"unknown order {self.order!r}")
            if self.bidirectional and p % 2 == 1:
                pts = pts[::-1]
            if self.reference_mm is not None and p == 0:
                seq.append(("reference", float(self.reference_mm), p))
            for x in pts:
                seq.append(("point", float(x), p))
                count += 1
                if self.reference_mm is not None and count % self.reference_every == 0:
                    seq.append(("reference", float(self.reference_mm), p))
        if self.reference_mm is not None and seq[-1][0] != "reference":
            seq.append(("reference", float(self.reference_mm), self.passes - 1))
        return seq


@dataclass
class ScanResult:
    acquisitions: pd.DataFrame
    samples: list[np.ndarray]
    plan: ScanPlan
    metadata: dict = field(default_factory=dict)

    def save(self, directory) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.acquisitions.to_csv(d / "acquisitions.csv", index=False)
        np.savez_compressed(d / "samples.npz", **{f"a{i:05d}": s for i, s in enumerate(self.samples)})
        meta = dict(self.metadata, plan=asdict(self.plan))
        (d / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
        return d

    @classmethod
    def load(cls, directory) -> ScanResult:
        d = Path(directory)
        df = pd.read_csv(d / "acquisitions.csv")
        with np.load(d / "samples.npz") as z:
            samples = [z[k] for k in sorted(z.files)]
        meta = json.loads((d / "metadata.json").read_text())
        plan_d = meta.pop("plan")
        plan_d["states"] = tuple(plan_d.get("states", ()))
        plan = ScanPlan(**plan_d)
        return cls(df, samples, plan, meta)


class Scanner:
    """Runs a :class:`ScanPlan` on any stage/probe pair implementing the base protocols."""

    def __init__(self, stage, probe, plan: ScanPlan, *, driver=None, now=time.monotonic, sleep=time.sleep,
                 home_first: bool = True, progress=None):
        self.stage, self.probe, self.plan, self.driver = stage, probe, plan, driver
        if plan.states and driver is None:
            raise ValueError("plan.states requires a coil driver")
        self.now, self.sleep = now, sleep
        self.home_first = home_first
        self.progress = progress

    def run(self) -> ScanResult:
        plan = self.plan
        for x in (plan.start_mm, plan.stop_mm, plan.reference_mm):
            if x is not None and not self.stage.min_mm <= x <= self.stage.max_mm:
                raise ValueError(f"{x} mm is outside the stage travel")
        if self.home_first:
            self.stage.home()
        t0 = self.now()
        rows, samples = [], []
        seq = plan.sequence()
        aborted = False
        try:
            for i, (kind, target, pass_idx) in enumerate(seq):
                enc = self.stage.move_to(target)
                self.sleep(plan.settle_s)
                # Alternate the state order point to point (AB, BA, ...) so linear drift
                # cancels in state differences.
                states = list(plan.states) or [None]
                if i % 2 == 1:
                    states = states[::-1]
                for state in states:
                    if state is not None:
                        self.driver.set_state(state)
                    t_start = self.now() - t0
                    data, temp = self.probe.acquire(plan.n_samples)
                    t_end = self.now() - t0
                    mean = data.mean(axis=0)
                    std = data.std(axis=0, ddof=1) if len(data) > 1 else np.zeros(3)
                    rows.append(dict(idx=i, kind=kind, pass_idx=pass_idx, state=state or "",
                                     target_mm=target, encoder_mm=enc,
                                     t_s=0.5 * (t_start + t_end), temp_c=np.nan if temp is None else temp,
                                     n=len(data), bx=mean[0], by=mean[1], bz=mean[2],
                                     sx=std[0], sy=std[1], sz=std[2]))
                    samples.append(data)
                if self.progress:
                    self.progress(i + 1, len(seq), rows[-1])
        except KeyboardInterrupt:
            aborted = True
            log.warning("scan interrupted after %d of %d acquisitions; keeping partial data", len(rows), len(seq))
        df = pd.DataFrame(rows)
        meta = dict(software=f"coldions {__version__}", python=platform.python_version(),
                    started_unix=time.time(), duration_s=self.now() - t0,
                    stage=type(self.stage).__name__, probe=type(self.probe).__name__,
                    firmware=getattr(self.probe, "firmware", None), aborted=aborted)
        return ScanResult(df, samples, plan, meta)


def apply_calibration(df: pd.DataFrame, calibration) -> pd.DataFrame:
    """Return a copy with calibrated ``bx, by, bz`` (raw values kept as ``raw_*``)."""
    out = df.copy()
    raw = df[["bx", "by", "bz"]].to_numpy()
    out[["raw_bx", "raw_by", "raw_bz"]] = raw
    temp = df["temp_c"].to_numpy() if "temp_c" in df else None
    cal = calibration.apply(raw, temp)
    out[["bx", "by", "bz"]] = cal
    # Rotate/scale the per-axis scatter too (diagonal approximation).
    scale = np.abs(np.asarray(calibration.soft_iron_inv)).sum(axis=1)
    out[["sx", "sy", "sz"]] = df[["sx", "sy", "sz"]].to_numpy() * scale
    return out


def correct_drift(df: pd.DataFrame, method: str = "linear") -> tuple[pd.DataFrame, np.ndarray]:
    """Subtract slow drift estimated from the reference revisits.

    ``method`` is ``"linear"`` (piecewise-linear interpolation between revisits) or
    ``"poly2"`` (quadratic in time).  Returns the corrected frame and the drift applied to
    each row (uT, shape (N, 3)).  Requires >= 2 reference acquisitions.
    """
    out = df.copy()
    drift = np.zeros((len(df), 3))
    state_col = df["state"].fillna("") if "state" in df else pd.Series([""] * len(df), index=df.index)
    # Drift is estimated per coil state (states share the drift but the reference field differs).
    t_all, d_all = [], []
    for state in state_col.unique():
        ref = df[(df["kind"] == "reference") & (state_col == state)].sort_values("t_s")
        if len(ref) < 2:
            raise ValueError("drift correction needs at least two reference acquisitions per state")
        b = ref[["bx", "by", "bz"]].to_numpy()
        t_all.append(ref["t_s"].to_numpy())
        d_all.append(b - b.mean(axis=0))
    t_ref = np.concatenate(t_all)
    order = np.argsort(t_ref)
    t_ref, b_ref = t_ref[order], np.concatenate(d_all)[order]
    t = df["t_s"].to_numpy()
    if method == "linear":
        drift = np.column_stack([np.interp(t, t_ref, b_ref[:, k]) for k in range(3)])
    elif method == "poly2":
        deg = min(2, len(t_ref) - 1)
        drift = np.column_stack([np.polyval(np.polyfit(t_ref, b_ref[:, k], deg), t) for k in range(3)])
    else:
        raise ValueError(method)
    out[["bx", "by", "bz"]] = df[["bx", "by", "bz"]].to_numpy() - drift
    return out, drift
