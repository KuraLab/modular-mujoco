# Two-module gait transitions

[Japanese LaTeX report](gait.tex) · [All 11 figures (PDF)](results/figures/gait.pdf) · [Experiment settings](results/data/configs.json) · [Closed-loop measurements](results/data/closed.csv) · [Open-loop measurements](results/data/open.csv)

The two oscillators have identical natural angular velocities. Throughout this study
`w = omega0 / pi`. The plots and report use the phase difference ψ = φ₂ − φ₁ and
its initial value ψ₀ in radians. For compatibility, the CLI and CSV fields
`psi0`, `mean_pi`, `final_pi`, `psi_pi` and the `psi` input in `map.csv` use multiples
of π. The traces and the map outputs `P` and `F` are already in radians.
The model is `test_2_tetra.xml`, with a fixed shaft and a common paddle spring constant in N·m/rad.

## Findings

At **k = 0.03 and sigma = 5**, all five off-symmetry starts reached in-phase locking
at w = 2.20 and 2.25. All five reached anti-phase locking at 2.75 through 2.90.
At **each sampled w from 2.40 through 2.65** both states occurred after 480 s.
At 2.50, starts of 0.05π and 0.25π reached 0, while 0.50π, 0.75π and 0.95π reached π.
Three of the 75 long trials remained unresolved by the convergence criteria.
These observations support a change of gait with a region of bistability.

![Outcomes for two observation windows](results/figures/02_basins.png)

The table brackets sign changes of finite-time log separation rates near each symmetry state
at k = 0.03. Each pair starts at ±0.01π about the reference phase difference.
The opposite signs signify contraction or expansion of the projected difference.
The rates are fitted from 15 to 60 s at matched positive section crossings,
stopping when separation exceeds 0.25 rad. A second test at sigma = 5 with half
the offset gave the same brackets. These are local numerical indications.
They do not classify a bifurcation or establish full-state orbital stability.

| sigma | Anti-phase becomes contracting, w | In-phase becomes expanding, w |
|---:|---:|---:|
| 0.1 | 2.30–2.35 | 2.55–2.60 |
| 1 | 2.30–2.35 | 2.60–2.65 |
| 3 | 2.30–2.35 | 2.65–2.70 |
| 5 | 2.30–2.35 | 2.70–2.75 |

For weak positive feedback, the measured interaction function predicts attraction where
its derivative is negative. At k = 0.03 the estimated anti-phase slope changes from
positive to negative between 2.3 and 2.4, and the in-phase slope changes from negative
to positive between 2.5 and 2.6. The anti-phase change also occurs at 1.8–1.9 for
k = 0.01 and at 2.5–2.6 for k = 0.1. Several other stiffness values give multiple sign
changes or small slopes. See [the full slope table](results/data/slopes.csv).
These are predictions from an averaged model. Closed-loop boundaries were refined only at k = 0.03.

For k = 0.03 the odd part of the open-loop interaction has sampled interior zero
crossings between w = 2.35 and 2.55. At w = 2.50 interpolation places them near
±0.438π, with positive slope. These are **repelling candidates under averaging**.
The grid cannot resolve their exact creation or disappearance. No attracting
intermediate branch was established. Larger gains shift the in-phase boundary.
At sigma = 0.1 the signs of predicted and observed drift agreed in 240/240 coarse
and 21/21 longer weak-feedback trials. Mean absolute errors were 5.92e-5 and
1.56e-5 rad/s. This comparison evaluates sigma times the periodic interpolation
of Gamma along the measured section phases and time averages it over the
same complete cycles as the measured drift. It is a local consistency check.
All 21 longer weak-feedback trials were still unresolved after 360 s.

### Mechanical memory and history

The [section probes](results/data/map.csv) start at phi1 = 0 with 64 identical phase
offsets for each of three preparations. These use the initial mechanical rest state,
16 s of phase-matched open-loop driving, or that driven state with opposite paddle
perturbations of ±0.02 rad and ∓0.2 rad/s. At w = 2.50 and psi = 0.50π,
the changes over the next cycle were +0.19426, −0.00125 and −0.00222 rad.
Thus a single scalar P does not describe all preparations. The plots show the
lifted responses without inferring a unique closed-loop multiplier or unstable branch.

Exact continuation carries both phases and the same MuJoCo data object into the
next step. Each direction starts independently at 0.50π. With steps of 0.1π or
0.05π and 120 s dwell, the trajectories followed different states across the band.
At 360 s and 0.05π, the downward run returned near zero at 2.20. The upward run
stayed on the symmetric trajectory even where nearby starts separated.

In a separate diagnostic, a 0.03 rad offset was added to phi2 on each upward
step and subtracted on each downward step. With the same 0.05π step,
the first endpoint past the halfway mark on ascent moved from 2.80 at 240 s
to 2.75 at 480 s. On descent it was 2.25 at both dwell times.
The central history dependence persists alongside independently observed bistability.
The precise loop width is sensitive to dwell and symmetry, so a quasi-static
hysteresis width cannot be assigned from these runs.

### Interpretation limits

In the 960 coarse trials, 203 met the in-phase criteria, 101 the anti-phase criteria,
53 showed repeatable modulation, and 603 were unresolved. No sustained full
phase slip was detected by the stated criterion. For k = 0, sigma = 5, w = 0.5
and psi0 = −0.875, the phase excursion reached 5.20 rad despite a repeatable
section value. Instantaneous phase velocity can become negative in this regime.

No MuJoCo warnings or nonfinite traces were detected. No motor reached the
torque cap. The speed or per-step displacement limiter engaged in up to 62.98%
of steps for one motor on the coarse grid. At k = 0.03 and sigma = 5 this fraction
rose markedly above w = 2.55. The results include the existing actuator limits,
fluid forces and joint stops. They establish frequency dependence in this model.
They do not isolate resonance as the cause. No time-step refinement, physical
calibration, full-state Floquet analysis or energy optimization was performed.

## LaTeX report

Upload [gait-overleaf.zip](gait-overleaf.zip) as a project and select LaTeX
for the bundled upLaTeX configuration. For an existing Japanese document,
copy the archive's `Figures/` and `gait-content.tex` into the project, load
`graphicx` and `subcaption` in the preamble and use `\input{gait-content}`.

The [individual PDF and PNG files](results/figures/panels) include axis labels
and legends. Edit subcaptions and figure captions in [gait.tex](gait.tex).
The final grid is shown as an overview with 24 additional standalone panels
available in the ZIP. After editing the source or regenerating the figures,
run `.venv/bin/python analysis/gait/overleaf.py` to refresh the ZIP.

To build the report
with upLaTeX, jsarticle and dvipdfmx, run from the repository root:

~~~bash
mkdir -p logs/gait-tex
cd analysis/gait
uplatex -halt-on-error -output-directory=../../logs/gait-tex gait.tex
dvipdfmx -o ../../logs/gait-tex/gait.pdf ../../logs/gait-tex/gait.dvi
~~~

The report is written to `logs/gait-tex/gait.pdf`. The combined figure PDF
in `results/figures` contains only the plots. To reuse a figure in another
document, copy its figure environment and adjust the graphics path.

## Reproduction

Run from the repository root. The study used Linux, Python 3.10, MuJoCo 3.3.7,
NumPy 2.2.6, Matplotlib 3.10.9 and g++ with C++17. The native loop is built
in a temporary directory against the Python wheel. It reads the demo constants
and uses the same model, Z = −cos(phi), clipped Flex input, torque PD and speed
limits. The regression test compares every step of three runs to `module_cpg.run_cpg`.

```bash
# Regenerate all figures directly from the included reduced data.
.venv/bin/python analysis/gait/plot.py analysis/gait/results/data logs/gait-plots

# Test controller parity, section interpolation, averaging and classification.
.venv/bin/python -m unittest discover -s analysis/gait

# Repeat the actual staged study in a new directory.
WORKERS=12 bash analysis/gait/run_study.sh logs/gait-repeat logs/gait-repeat-results

# Example custom grid. Use "open" for sigma = 0 or "continue" for two directions.
.venv/bin/python analysis/gait/sweep.py closed logs/gait-example \
  --grid 2.2 2.9 .05 --k .03 --sigma 5 --phases 16 --duration 120 --burn 60 --workers 8
.venv/bin/python analysis/gait/reduce.py logs/gait analysis/gait/results/data
```

`sweep.py --help` lists grid, explicit frequency, initial phase, worker and logging
options. Its defaults describe the requested complete grid of 17,664 closed-loop
trials. The study script selects subsets and avoids running that grid blindly.
The standalone plot script expects the study's named datasets and parameter slices.
Use the CSV/NPZ outputs to inspect other grids. Each raw experiment directory
must be new to prevent overwriting earlier results.

| Dataset | Sampling | Duration / discarded (s) |
|---|---|---|
| coarse | 6 stiffnesses × 4 gains × 10 frequencies from 0.5 to 5.0 × 4 off-symmetry starts | 120 / 60 |
| fine | k = 0.03, sigma = 5, 2.2–2.9 by 0.05, 16 starts on [−π, π) | 120 / 60 |
| long | Same band and gain, five positive starts | 480 / 360 |
| weak | k = 0.03, sigma = 0.1, w = 2.2, 2.5, 2.8, seven starts | 360 / 60 |
| probes, probes_half | Paired local perturbations near 0 and π | 60 / 15 |
| open_coarse, open_fine | 16 fixed phase differences, 10 and 15 frequencies respectively | 28 / 12 and 32 / 16 |
| slopes | All 6 stiffnesses × 46 frequencies × 4 phase probes | 28 / 12 |
| path, kick | Exact continuation and offset controls | 120–480 / first half |

### Data and criteria

The local `logs/gait/` directory contains the full raw outputs and is ignored by Git.
Each NPZ has columns `phi1, phi2, S1, S2, motor1, motor2, paddle1, paddle2` in
`trace` every 20 ms, `section` pairs of time and lifted psi interpolated from
1 ms samples, and `first` and `last` vectors of phases, qpos and qvel. The
reducer verifies continuity of those vectors across each sweep. The CSV
columns `torque1/2` and `speed1/2` are per-motor fractions of simulated steps.
Open-loop Gamma averages use 1 ms trapezoidal integration over whole cycles
after burn-in, with fractional end points. `cycle_sd` records between-cycle variation.
Local open-loop derivatives use centered differences at ±0.025π about 0 and π.
Interior roots use linear interpolation of the odd component from opposite phase samples.

The compact [data directory](results/data) contains the per-run statistics, all map
probes, drift comparisons, growth rates, selected plot traces, run settings and warnings.
The closed-loop table retains circular mean and resultant length R, circular deviation,
lifted end-to-end rate, least-squares trend, excursion and stroboscopic spread.

* A lock requires at least five retained crossings, section span below 0.008 rad,
  absolute section and time trends below 1e−4 rad/s, absolute mean velocity
  difference below 3e−4 rad/s, R above 0.9999 and excursion below 0.025 rad.
* Circular distances below 0.03 rad identify 0 or π. Other candidates require
  section trend below 1e−6 rad/s in magnitude and span below 0.001 rad.
  Short perturbation probes serve only for growth estimates.
* Periodic modulation requires the same section bounds, a larger excursion,
  absolute trend below 3e−4 rad/s and repeatability within 20% of the excursion
  at 32 samples per cycle. Full-slip drift requires at least 2π excursion and
  absolute net rate above 0.001 rad/s. Other trials remain unresolved.

All thresholds describe finite observation windows. Exact symmetry starts in
the figures are identified separately from evidence of attraction.
