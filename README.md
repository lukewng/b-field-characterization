# b-field characterization

`qaxismap`: maps the quantization-axis field of an ion trap. a Thorlabs Z825B (KDC101) steps an AK09918 magnetometer
25 mm along the axis, the coils are switched H± / anti-H± at every point, and the map is fitted jointly to an exact
(elliptic-integral) Biot–Savart model of the coil pair.

NUS Centre for Quantum Technologies, Mukherjee group.

> rebuilt dec 2026. all numbers below come from the simulated rig, not hardware. coil geometry in
> `examples/rig.toml` is a placeholder until I have the as-built dimensions.

![](examples/results/simulated_run/field_profiles.png)

## why switch the coils

one Helmholtz scan through the uniform centre fits fine (χ²/dof ≈ 1) but can't locate the probe: condition number
~10⁷, parameter correlations > 0.99.

- ±I half-differences cancel sensor offset, ambient field and linear drift (AB/BA ordering) exactly.
- anti-Helmholtz gives a ~19 µT/mm gradient that pins the probe position. joint fit shares the geometry.

condition number goes to 146, no |ρ| > 0.95.

## what came out

one campaign: 51 points × 2 passes × 4 states × 50 samples, 21.5 min. χ²/dof = 0.96 (297 dof).

| | truth | fit | stat | syst |
|---|---|---|---|---|
| coil centre on stage (mm) | 13.100 | 13.0979 | 0.0004 | 0.0027 |
| lateral x₀ / y₀ (µm) | 900 / −600 | 899.4 / −599.7 | 0.9 / 1.0 | 0.8 / 0.9 |
| scan-axis tilt x / y (mrad) | 12.0 / −8.0 | 11.93 / −7.96 | 0.07 | 0.02 |
| sensor rotation a / b (mrad) | 21.0 / −14.0 | 21.66 / −13.49 | 0.008 | 0.32 |
| centre field (µT) | 609.45 | 609.92 | 0.005 | 5.7 |

| rms residual | design model | fit |
|---|---|---|
| Helmholtz | 9.5 µT | 0.034 µT |
| anti-Helmholtz | 8.9 µT | 0.033 µT |

- centre field 6.099 G → S½ Larmor 17.07 ± 0.16 MHz (g = 2). 117 ppm peak-to-peak over ±0.5 mm.
- stat errors are tiny. calibration dominates: tumble calibration leaves ~0.3 mrad cross-axis error, and absolute
  scale is only as good as the reference |B| (0.5% assumed → 5.7 µT).
- z₀ bias is the 2×10⁻⁴ stage scale error in the sim, exactly its 1σ in the budget.

## does the error bar mean anything

30 independent campaigns (new noise, calibration, drift each run):

![](examples/results/coverage.png)

pull std 0.86, 72% within 1σ. stat-only pulls on the geometry: std 0.90–1.26. budget is honest, slightly
conservative on gain.

## sim includes what the fit doesn't

8 µm backlash, 2×10⁻⁴ stage scale, 0.5 µm encoder noise, 0.45 µT sensor noise, 0.15 µT quantisation, hard + soft
iron, 0.2–0.6 µT/K temperature coefficient on a random-walk temperature, ~1 µT/h lab drift.

## run

```bash
pip install -e ".[dev]" && pytest                    # 29 tests, ~7 s
qaxismap simulate --config examples/rig.toml --out runs/sim
python examples/coverage_study.py --runs 30           # ~80 s

# rig (windows + kinesis, arduino on firmware/field_probe)
qaxismap noise   --port COM4 --seconds 600
qaxismap tumble  --port COM4 --magnitude 45.3 --out cal.json
qaxismap scan    --config examples/rig.toml --out runs/scan1
qaxismap analyze runs/scan1 --config examples/rig.toml --calibration cal.json
```

`src/qaxismap/`: `physics` (coil fields), `model` (stage → reading), `calibration` (ellipsoid + bootstrap, κ),
`scan`, `analysis` (joint fit), `systematics`, `hardware/` (KDC101, serial probe, SCPI supply, sim).

MIT
