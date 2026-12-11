"""Rig description loaded from a TOML file (see ``examples/rig.toml``)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .model import ProbeModel
from .physics import CoilSystem, coil_pair
from .scan import ScanPlan


@dataclass
class CoilGeometry:
    radius_mm: float
    n_turns: int
    separation_mm: float
    current_a: float = 1.0
    length_mm: float = 0.0
    thickness_mm: float = 0.0
    n_radial: int = 1
    n_axial: int = 1
    axis: tuple = (0.0, 0.0, 1.0)

    def system(self, mode: str = "helmholtz", current_a: float | None = None) -> CoilSystem:
        """``mode`` is "helmholtz" (currents parallel) or "anti" (anti-parallel)."""
        if mode not in ("helmholtz", "anti"):
            raise ValueError(f"unknown coil mode {mode!r}")
        return coil_pair(self.radius_mm * 1e-3, self.n_turns, self.current_a if current_a is None else current_a,
                         separation=self.separation_mm * 1e-3, anti=(mode == "anti"), axis=self.axis,
                         length=self.length_mm * 1e-3, thickness=self.thickness_mm * 1e-3,
                         n_radial=self.n_radial, n_axial=self.n_axial)


@dataclass
class DifferentialPair:
    name: str
    plus: str
    minus: str
    mode: str


@dataclass
class RigConfig:
    coil: CoilGeometry
    scan: ScanPlan
    differential: list[DifferentialPair]
    nominal: ProbeModel
    stage: dict = field(default_factory=dict)
    probe: dict = field(default_factory=dict)
    driver: dict = field(default_factory=dict)
    simulation: dict = field(default_factory=dict)
    systematics: dict = field(default_factory=dict)
    ion: dict = field(default_factory=dict)
    source: str = ""

    def state_systems(self, currents: dict | None = None) -> dict:
        """Coil system for every named state.  ``currents`` overrides |I| per mode (used by the
        simulator to model supplies that do not deliver exactly the nominal current)."""
        currents = currents or {}
        out = {}
        for p in self.differential:
            i = currents.get(p.mode, self.coil.current_a)
            out[p.plus] = self.coil.system(p.mode, +i)
            out[p.minus] = self.coil.system(p.mode, -i)
        return out


def load_config(path) -> RigConfig:
    path = Path(path)
    with open(path, "rb") as f:
        d = tomllib.load(f)
    coil = CoilGeometry(**d["coil"])
    scan_d = dict(d.get("scan", {}))
    if "states" in scan_d:
        scan_d["states"] = tuple(scan_d["states"])
    plan = ScanPlan(**scan_d)
    diff = [DifferentialPair(**p) for p in d.get("analysis", {}).get("differential", [])]
    nominal = ProbeModel(**d.get("analysis", {}).get("nominal_probe", {}))
    return RigConfig(coil=coil, scan=plan, differential=diff, nominal=nominal, stage=d.get("stage", {}),
                     probe=d.get("probe", {}), driver=d.get("driver", {}), simulation=d.get("simulation", {}),
                     systematics=d.get("systematics", {}), ion=d.get("ion", {}), source=str(path))
