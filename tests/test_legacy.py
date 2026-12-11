"""The bug-fixed legacy scripts keep working (pure functions only - no hardware)."""
import importlib.util
from pathlib import Path

import pytest

LEGACY = Path(__file__).resolve().parents[1] / "legacy"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, LEGACY / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_legacy_scan_positions():
    m = _load("thorlab_control")
    assert m.scan_positions(10, 0.1)[-1] == 10
    assert len(m.scan_positions(10, 0.1)) == 101
    with pytest.raises(ValueError):
        m.scan_positions(10, 0)
    with pytest.raises(ValueError):
        m.scan_positions(30, 1)


def test_legacy_parser_accepts_negative_values():
    pytest.importorskip("serial")
    m = _load("arduino_measure")
    assert m.parse_line("T25.25x-1y10z49") == {"t": 25.25, "x": -1.0, "y": 10.0, "z": 49.0}
    assert m.parse_line('{"i": 1, "X": -0.3, "Y": 2, "Z": 3, "T": 24.0}')["x"] == -0.3
