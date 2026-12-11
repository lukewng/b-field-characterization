"""Parsing of the serial lines produced by the field-probe firmware.

Three formats are understood so that data from every firmware generation can be loaded:

* current firmware (``firmware/field_probe``): JSON with raw counts, e.g.
  ``{"k": 3, "t_us": 123456, "raw": [-12, 40, 3301], "ovf": 0}``
* legacy JSON from ``legacy/imu.ino``: ``{"i": 0, "X": -1.8, "Y": 6.0, "Z": 495.3}``
* legacy compact text: ``T25.25x-1y10z49``
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .constants import AK09918_UT_PER_LSB

_NUM = r"[-+]?\d+(?:\.\d+)?"
_COMPACT = re.compile(rf"T(?P<t>{_NUM})x(?P<x>{_NUM})y(?P<y>{_NUM})z(?P<z>{_NUM})")


@dataclass(frozen=True)
class ProbeSample:
    """One magnetometer sample in sensor-frame microtesla."""

    bx: float
    by: float
    bz: float
    temp_c: float | None = None
    t_us: int | None = None
    seq: int | None = None
    overflow: bool = False


@dataclass(frozen=True)
class AcquisitionFooter:
    n: int
    temp_c: float | None
    data_overruns: int = 0


def parse_line(line: str, lsb_ut: float = AK09918_UT_PER_LSB):
    """Parse one line; returns a :class:`ProbeSample`, an :class:`AcquisitionFooter`, a dict
    (other JSON replies) or ``None`` for anything unrecognised (e.g. "Waiting Sensor")."""
    line = line.strip()
    if not line:
        return None
    m = _COMPACT.fullmatch(line)
    if m:
        d = {k: float(v) for k, v in m.groupdict().items()}
        return ProbeSample(d["x"], d["y"], d["z"], temp_c=d["t"])
    if not line.startswith("{"):
        return None
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    if "raw" in d:
        x, y, z = (float(v) * lsb_ut for v in d["raw"])
        return ProbeSample(x, y, z, temp_c=d.get("temp_c"), t_us=d.get("t_us"), seq=d.get("k"),
                           overflow=bool(d.get("ovf", 0)))
    if {"X", "Y", "Z"} <= d.keys():
        return ProbeSample(float(d["X"]), float(d["Y"]), float(d["Z"]), temp_c=d.get("T"),
                           seq=d.get("i"), overflow=bool(d.get("overflow", False)))
    if "done" in d:
        return AcquisitionFooter(n=int(d["done"]), temp_c=d.get("temp_c"), data_overruns=int(d.get("dor", 0)))
    return d
