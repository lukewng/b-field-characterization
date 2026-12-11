"""A digital twin of the rig, used for testing, for rehearsing scans and for checking that the
analysis recovers known parameters with honest uncertainties.

The simulation deliberately includes effects that the fit model does *not* contain, so that
the full pipeline (calibration, drift correction, fitting) is exercised:

* lead-screw backlash, encoder noise and a small scale error on the stage;
* magnetometer white noise, 0.15 uT quantisation, hard-iron offset and soft-iron distortion;
* a temperature random walk coupled to the sensor through a temperature coefficient;
* slow offset drift (e.g. building / lab field drift) that is linear in time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..constants import AK09918_RANGE_UT, AK09918_UT_PER_LSB, Z825_TRAVEL_MM
from ..model import ProbeModel
from ..physics import CoilSystem


class SimulatedClock:
    """Virtual time so long simulated scans run instantly."""

    def __init__(self):
        self.t = 0.0

    def advance(self, dt: float) -> None:
        self.t += dt


class SimulatedStage:
    def __init__(self, clock: SimulatedClock, *, backlash_mm: float = 0.008, approach_backlash_mm: float = 0.05,
                 encoder_noise_mm: float = 0.0005, scale_error: float = 2e-4, speed_mm_s: float = 2.3,
                 min_mm: float = 0.0, max_mm: float = Z825_TRAVEL_MM, rng=None):
        self.clock = clock
        self.backlash_mm = backlash_mm
        self.approach_backlash_mm = approach_backlash_mm
        self.encoder_noise_mm = encoder_noise_mm
        self.scale_error = scale_error
        self.speed = speed_mm_s
        self.min_mm, self.max_mm = min_mm, max_mm
        self.rng = rng or np.random.default_rng()
        self._cmd = 0.0
        self.true_mm = 0.0
        self._last_dir = 1.0

    def home(self) -> None:
        self.clock.advance(self.true_mm / self.speed + 5.0)
        self._cmd = self.true_mm = 0.0
        self._last_dir = 1.0

    def _move_raw(self, target: float) -> None:
        d = np.sign(target - self._cmd) or self._last_dir
        self.clock.advance(abs(target - self._cmd) / self.speed + 0.3)
        self._cmd = target
        self._last_dir = d
        # A reversal leaves the carriage short of the commanded position by the backlash.
        lag = self.backlash_mm if d < 0 else 0.0
        self.true_mm = target * (1 + self.scale_error) + lag

    def move_to(self, position_mm: float) -> float:
        if not self.min_mm <= position_mm <= self.max_mm:
            raise ValueError(f"{position_mm} mm outside soft limits")
        if self.approach_backlash_mm > 0 and position_mm < self._cmd:
            self._move_raw(max(self.min_mm, position_mm - self.approach_backlash_mm))
        self._move_raw(position_mm)
        return self.position()

    def position(self) -> float:
        return self._cmd + self.rng.normal(0, self.encoder_noise_mm)

    def close(self) -> None:
        pass


@dataclass
class SensorImperfections:
    noise_ut: float = 0.45
    hard_iron_ut: tuple = (-12.0, 7.5, 21.0)
    soft_iron: tuple = ((1.03, 0.012, -0.006), (0.012, 0.985, 0.009), (-0.006, 0.009, 1.01))
    kappa_ut_per_k: tuple = (0.35, -0.2, 0.6)
    temp_walk_k_per_sqrt_s: float = 0.012
    offset_drift_ut_per_h: tuple = (0.8, -0.5, 1.5)
    rate_hz: float = 100.0


class SimulatedProbe:
    """Magnetometer whose reading follows ``truth`` (a :class:`ProbeModel`) at the stage's
    *true* position, plus the imperfections above."""

    def __init__(self, clock: SimulatedClock, stage: SimulatedStage, system: CoilSystem, truth: ProbeModel,
                 imperfections: SensorImperfections | None = None, temp0_c: float = 24.0, rng=None,
                 driver: SimulatedCoilDriver | None = None):
        self.clock, self.stage, self.system, self.truth = clock, stage, system, truth
        self.driver = driver
        self.imp = imperfections or SensorImperfections()
        self.rng = rng or np.random.default_rng()
        self.temp_c = temp0_c
        self._t_last = clock.t

    def _update_temperature(self) -> None:
        dt = self.clock.t - self._t_last
        if dt > 0:
            self.temp_c += self.rng.normal(0, self.imp.temp_walk_k_per_sqrt_s * np.sqrt(dt))
            self._t_last = self.clock.t

    def active_system(self) -> CoilSystem:
        return self.driver.active_system() if self.driver is not None else self.system

    def field_at(self, s_true_mm: float) -> np.ndarray:
        """Noise-free, perfectly calibrated reading (uT) at the true stage position."""
        return self.truth.predict(self.active_system(), np.array([s_true_mm]))[0]

    def acquire(self, n: int):
        self._update_temperature()
        clean = self.field_at(self.stage.true_mm)
        drift = np.asarray(self.imp.offset_drift_ut_per_h) * self.clock.t / 3600.0
        thermal = np.asarray(self.imp.kappa_ut_per_k) * (self.temp_c - self.truth.t_ref_c)
        ideal = clean + drift + thermal
        raw = ideal @ np.asarray(self.imp.soft_iron).T + np.asarray(self.imp.hard_iron_ut)
        samples = raw + self.rng.normal(0, self.imp.noise_ut, size=(n, 3))
        samples = np.round(samples / AK09918_UT_PER_LSB) * AK09918_UT_PER_LSB
        if np.any(np.abs(samples) > AK09918_RANGE_UT):
            raise RuntimeError("simulated magnetometer overflow")
        self.clock.advance(n / self.imp.rate_hz + 0.25)
        temp_reading = np.round(self.temp_c / 0.25) * 0.25  # MAX6675 resolution
        return samples, float(temp_reading)

    def rotate_in_uniform_field(self, b_ut, n_orientations: int = 400, samples: int = 10):
        """Readings while the probe is tumbled in a uniform field ``b_ut`` (e.g. the lab field
        with coils off) - the data used for hard/soft-iron calibration."""
        q = self.rng.normal(size=(n_orientations, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        w, x, y, z = q.T
        rots = np.stack([
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
        ideal = np.einsum("nij,j->ni", rots, np.asarray(b_ut, dtype=float))
        raw = ideal @ np.asarray(self.imp.soft_iron).T + np.asarray(self.imp.hard_iron_ut)
        noise = self.rng.normal(0, self.imp.noise_ut / np.sqrt(samples), size=raw.shape)
        return raw + noise

    def close(self) -> None:
        pass


class SimulatedCoilDriver:
    """Switches between true coil systems.  ``systems`` maps state name -> CoilSystem
    (the *true* currents, which may differ from the nominal ones the analysis assumes)."""

    def __init__(self, clock: SimulatedClock, systems: dict, settle_s: float = 0.5):
        self.clock = clock
        self.systems = dict(systems)
        self.states = tuple(systems)
        self.settle_s = settle_s
        self.state = self.states[0]

    def set_state(self, name: str) -> None:
        if name != self.state:
            self.state = name
            self.clock.advance(self.settle_s)

    def active_system(self) -> CoilSystem:
        return self.systems[self.state]

    def close(self) -> None:
        pass


@dataclass
class SimulatedRig:
    """Convenience bundle of a simulated stage and probe sharing a clock."""

    system: CoilSystem | dict
    truth: ProbeModel
    imperfections: SensorImperfections = field(default_factory=SensorImperfections)
    seed: int | None = None

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.clock = SimulatedClock()
        self.stage = SimulatedStage(self.clock, rng=self.rng)
        if isinstance(self.system, dict):
            self.driver = SimulatedCoilDriver(self.clock, self.system)
            first = next(iter(self.system.values()))
        else:
            self.driver, first = None, self.system
        self.probe = SimulatedProbe(self.clock, self.stage, first, self.truth, self.imperfections,
                                    rng=self.rng, driver=self.driver)

    def now(self) -> float:
        return self.clock.t
