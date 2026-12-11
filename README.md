# Cold Ions: quantization-axis magnetic field mapping

Automated mapping and model-based characterisation of the quantization-axis magnetic field of an
ion trap.  A motorised Thorlabs actuator steps a 3-axis magnetometer along the quantization axis;
the coils are switched between field configurations at every point; and the calibrated,
drift-corrected field map is fitted jointly to a Biot–Savart model of the coil system so that the
experiment can be compared quantitatively with simulation.

Built from the code for a research project at the NUS Centre for Quantum Technologies
(PI: Prof. Manas Mukherjee; supervisor: Dr. Jianwei Lee), which extended an NUS undergraduate
final-year project.  The original lab code was written by my lab partner
[@puriishaan](https://github.com/puriishaan) ([original repository](https://github.com/puriishaan/Thorlabs-Actuator-Magnometer-Code));
it is preserved and bug-fixed in [`legacy/`](legacy/), and the git history shows the original
import followed by the fixes.

> **Status.** Every result below comes from the built-in simulated rig (digital twin) and the unit
> tests.  The hardware drivers (`KDC101Stage`, `SerialFieldProbe`, `SCPICoilDriver`) and the
> firmware follow the vendor APIs and pass a syntax check, but this version has not yet been run on
> the physical rig.  The coil geometry in `examples/rig.toml` is a placeholder, not the as-built
> CQT coils.

## The problem

An ion's quantization axis and Zeeman splittings are set by the local magnetic field, so you need
to know that field's magnitude, direction and gradient at the ion.  Direct measurement at the ion
is impossible once the vacuum system is closed, so the coils are characterised beforehand: a probe
is scanned through the field and the map is compared with the coil model.

The original setup stepped the actuator and streamed magnetometer readings separately, with no
link between reading and position.  This repository turns that into a measurement whose systematic
uncertainties are quantified.

## Method

```
 tumble calibration ─┐
 temperature run ────┼─► SensorCalibration (hard/soft iron, κ, bootstrap uncertainty)
                     │
 ScanPlan ─► Scanner ┼─► per point: move (single-sided approach) → settle →
   (interleaved order,   for state in H+, H−, A+, A− (AB/BA alternation): acquire 50 samples
    reference revisits,  ─► acquisitions.csv + samples.npz + metadata.json
    bidirectional passes)
                     │
 analysis ───────────┴─► calibrate → drift-correct (reference revisits) → aggregate repeats →
                         half-differences (H+ − H−)/2, (A+ − A−)/2 → joint fit →
                         design-vs-fit comparison → systematic budget → ion-relevant quantities
```

**Field model** ([`physics.py`](src/coldions/physics.py)).  The exact field of each current filament
comes from complete elliptic integrals; each winding pack is discretised into filaments, and coils
can have any position and orientation.  Verified against brute-force Biot–Savart integration
(agreement to 1e-13), ∇·B = 0, ∇×B = 0, and the analytic Helmholtz centre field and its
(144/125)(z/R)⁴ non-uniformity.

**Measurement model** ([`model.py`](src/coldions/model.py)).  The sensor sits at
p(s) = p₀ + s·û(tilt_x, tilt_y) in the coil frame, and the magnetometer reports
m = g·R(rot_a, rot_b)·B(p) + o + κ(T − T_ref).  The parameters are lateral and axial offsets,
scan-axis tilt, sensor orientation, gain (coil current × sensor scale) and offset (sensor offset +
ambient field).

**Why the coils are switched.**  A single scan through the uniform centre of a Helmholtz-like pair
fits the data perfectly but barely constrains the geometry: parameter correlations exceed 0.99 and
the condition number is about 10⁷.  Two changes fix this:

1. **Polarity reversal.** Half-differences between +I and −I states cancel the sensor offset, the
   ambient field and (with AB/BA ordering) linear drift exactly, which removes three nuisance
   parameters.
2. **Anti-Helmholtz mode.** Reversing one coil gives a strong, nearly linear gradient that pins
   down where the probe is.  A joint fit shares the geometry between the gradient data and the
   Helmholtz data, and the Helmholtz data then gives the field the ion actually sees.

With both modes the condition number falls to about 150 and no correlation exceeds 0.95.
`tests/test_pipeline.py::test_single_helmholtz_scan_is_ill_conditioned` checks this.

**Calibration** ([`calibration.py`](src/coldions/calibration.py)).  An ellipsoid fit to tumble data
removes hard-iron and soft-iron errors.  Its own uncertainty comes from bootstrap resampling and
feeds the systematic budget.  The temperature coefficient comes from a warm-up run, regressed
jointly with a polynomial drift term.  Tumbling cannot fix the absolute scale, so a reference
magnitude (e.g. from a fluxgate) is an explicit input.

**Uncertainties** ([`analysis.py`](src/coldions/analysis.py), [`systematics.py`](src/coldions/systematics.py)):
- Statistical errors come from the burst standard error, with visit-to-visit scatter used once a
  point has three or more visits.
- Stage position error enters through the effective-variance method.
- The covariance comes from the Jacobian, scaled by the Birge ratio when χ²/dof > 1.
- Systematic errors come from full re-analysis with each assumption shifted by 1σ: stage scale,
  coil radius and separation, magnetometer scale, the three cross-axis terms and the three axis
  gains.

## Backtest

The digital twin ([`hardware/sim.py`](src/coldions/hardware/sim.py)) deliberately includes effects
the fit model does not: backlash, stage scale error, encoder noise, 0.15 µT quantisation, hard and
soft iron, a temperature random walk with a temperature coefficient, and lab-field drift.

**Single campaign** (`coldions simulate --config examples/rig.toml --out ...`; full output in
[`examples/results/`](examples/results/)):

| | design model (no free parameters) | fitted model |
|---|---|---|
| Helmholtz rms residual | 9.5 µT | 0.034 µT |
| anti-Helmholtz rms residual | 8.9 µT | 0.033 µT |
| joint χ²/dof | — | 0.96 (297 dof) |

The recovered probe geometry matches the simulated truth.  For example, the stage position of
the coil centre comes out at 13.0979 ± 0.0004 (stat) ± 0.0027 (syst) mm against a truth of
13.1 mm.  The centre field is 609.9 ± 5.7 µT (syst-dominated) against a truth of 609.5 µT.

![field profiles](examples/results/simulated_run/field_profiles.png)

**Coverage over 30 independent campaigns** ([`examples/coverage_study.py`](examples/coverage_study.py)):
the pulls (fit − truth)/σ_total have a standard deviation of 0.86, with 72% inside ±1σ.  The
statistical-only pulls of the stage geometry have a standard deviation of about 1.0, so the
statistical errors are honest.  The sensor-orientation and gain parameters are dominated by
calibration systematics, which the budget covers.

![coverage](examples/results/coverage.png)

## Usage

```bash
pip install -e ".[dev]"          # add [hardware] on the lab PC for pyserial
pytest                           # 31 tests, ~6 s

# Rehearse on the digital twin
coldions simulate --config examples/rig.toml --out runs/sim

# On the rig (Windows + Thorlabs Kinesis; Arduino flashed with firmware/field_probe)
coldions noise   --port COM4 --seconds 600               # Allan deviation → choose n_samples
coldions tumble  --port COM4 --magnitude 45.3 --out cal.json
coldions scan    --config examples/rig.toml --out runs/2026-01-15
coldions analyze runs/2026-01-15 --config examples/rig.toml --calibration cal.json
```

`analyze` writes `report.json`, `fit_table.csv`, `systematics.csv`, `aggregated.csv` and three
figures (field profiles with residuals, drift/temperature/correlation diagnostics, error budget).

## Layout

```
src/coldions/
  physics.py        elliptic-integral coil fields, winding packs, Helmholtz/anti pairs, homogeneity
  model.py          stage position → sensor reading
  calibration.py    ellipsoid fit + bootstrap, temperature coefficient
  scan.py           ScanPlan, Scanner, drift correction, on-disk format
  analysis.py       aggregation, differential datasets, joint fit, Allan deviation
  systematics.py    perturbation-based systematic budget
  pipeline.py       end-to-end analysis and report
  hardware/         KDC101 (Kinesis ctypes), serial probe, SCPI coil driver, simulated rig
firmware/field_probe/   Arduino command/response firmware (raw counts, 100 Hz bursts)
legacy/                 original lab code, bug-fixed (see legacy/README.md)
examples/               rig config, coverage study, results
tests/                  physics, protocol, calibration, scanning, end-to-end, legacy
```
