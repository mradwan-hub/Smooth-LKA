# Smooth Lane Keep Assist via Curvature-Constrained Cubic Bézier Path Planning: Simulation Code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24940744.svg)](https://doi.org/10.5281/zenodo.24940744)

This repository contains `smooth_lka_simulation.py`, the Python simulation framework that accompanies the manuscript

> **[Author One], [Author Two], [Author Three].** *Proactive and Smooth Lane Keeping Assistance via Curvature-Constrained Cubic Bézier Path Planning to the Lane Centre.* Submitted to the *International Journal of Intelligent Robotics and Applications* (Springer), [year].

The script implements the proposed proactive lane keeping assistance (LKA) function and a conventional reactive LKA baseline. It runs all closed-loop scenarios of the paper and reproduces the simulation figures (Figs. 3–14) and the result tables (Tables 2 and 3).

---

## 1. Concept in brief

At every control cycle (50 Hz) the proactive LKA:

1. **Selects a goal** on the lane centre at the maximum trusted detection range `L_det` of the front sensor.
2. **Plans a cubic Bézier path** from the current vehicle pose to that goal, in a local chord frame (x<sub>P</sub>, y<sub>P</sub>). The path has one symmetric shape parameter `b`, obtained in closed form from a quadratic equation. With this `b`, the initial path curvature equals the current vehicle curvature, limited to the speed-dependent comfort bound κ<sub>lim</sub>(v) = a<sub>lat,max</sub>/v².
3. **Projects infeasible requests** onto the admissible initial-curvature interval. The interval is computed in closed form (Proposition 1, reparametrisation u = 1/b).
4. **Activates the LKA** when the planned path touches the internal safety boundaries inside the lane markings. This is a feasibility-based trigger, not a distance-based one.
5. **Tracks the path** with a receding-horizon preview law and a robust horizon adaptation, and hands control back when the vehicle is centred and aligned.

The baseline is a reactive LKA that triggers on distance to the line. It applies a saturated PD correction and releases when the heading points back into the lane.

---

## 2. Requirements

| Package | Tested version |
|---|---|
| Python | 3.12 (any Python ≥ 3.9 should work) |
| NumPy | 2.2 |
| SciPy | 1.15 (`scipy.spatial.cKDTree`) |
| Matplotlib | 3.10 |

Installation:

```bash
pip install numpy scipy matplotlib
```

No other dependencies, GPU or internet connection are needed.

---

## 3. Usage

Run the complete study (all scenarios, sweeps, ablation and figures):

```bash
python smooth_lka_simulation.py
```

By default, results go to the folder `./figures`. To choose another folder, set the environment variable `LKA_OUT`:

```bash
# Linux / macOS
LKA_OUT=results python smooth_lka_simulation.py
# Windows (PowerShell)
$env:LKA_OUT="results"; python smooth_lka_simulation.py
```

A full run takes about 20 s on a standard laptop. The simulation is fully deterministic (no random numbers), so repeated runs give identical results.

---

## 4. Outputs

| File | Content | Manuscript |
|---|---|---|
| `fig02_bezier_geometry.png` | Bézier family in the chord frame: paths and control polygons, curvature profiles, and the initial-curvature map κ<sub>0</sub>(b) with comfort bounds | Fig. 3 |
| `fig03_speed_curvature.png` | Speed-dependent curvature limit; planned lateral acceleration at different speeds | Fig. 4 |
| `fig01_concept_activation.png` | Path-based activation in scenario S2 (top view and lane frame) | Fig. 5 |
| `fig_S1_lane_view.png`, `fig_S1_timeseries.png` | S1: straight road, slow drift, 25 m/s | Figs. 6–7 |
| `fig_S2_lane_view.png`, `fig_S2_timeseries.png` | S2: bend R = 500 m, understeering driver, 25 m/s | Figs. 8–9 |
| `fig_S3_lane_view.png`, `fig_S3_timeseries.png` | S3: S-curve R = 400 m, understeering driver, 22 m/s | Figs. 10–11 |
| `fig08_metrics_comparison.png` | Comfort and safety metrics, reactive vs. proposed | Fig. 12 |
| `fig09_speed_sweep.png` | Speed sweep 15–35 m/s (S-curve R = 700 m) | Fig. 13 |
| `fig10_range_sweep.png` | Sensitivity to the detection range L<sub>det</sub> = 30–110 m | Fig. 14 |
| `metrics.json` | All numerical results: `scenarios`, `speed_sweep`, `range_sweep`, `ablation`, `params` | Tables 2–3 and text |

Figs. 1 (functional architecture) and 2 (coordinate frames and geometry) of the manuscript are schematic drawings. This script does not generate them.

### Metrics reported in `metrics.json`

| Key | Definition |
|---|---|
| `max_abs_ey` | maximum absolute lateral offset of the vehicle centre from the lane centre [m] |
| `min_dist_to_line` | minimum distance between the vehicle edge and the lane marking [m] |
| `peak_ay`, `peak_ay_corr`, `rms_ay_corr` | total lateral acceleration and corrective part a<sub>y</sub> − v²κ<sub>road</sub> [m/s²] |
| `peak_jerk`, `rms_jerk` | lateral jerk [m/s³] |
| `rms_steer_rate_deg` | RMS front-wheel steering rate [deg/s] |
| `n_activations`, `active_time_pct` | number of LKA activations and share of active time [%] |
| `time_near_edge_s` | time spent less than 0.2 m from a marking [s] |
| `plan_time_us_python` | mean execution time of one planning call in interpreted Python [µs] |

---

## 5. Code structure

| Function | Purpose | Manuscript equations |
|---|---|---|
| `bezier_local(M, t0, tf, b, n)` | Bézier polynomials, derivatives and curvature in the chord frame | (7)–(9) |
| `kappa_of_u(u, M, t0, tf)` | initial curvature as a function of u = 1/b | (14) |
| `kappa_interval(M, t0, tf)` | closed-form admissible initial-curvature interval | (15) |
| `solve_b(M, t0, tf, kappa)` | closed-form shape parameter (root closest to b = 1/3) | (12), (13), (16) |
| `plan_bezier(...)` | complete planner: chord frame, driving direction, curvature projection, global path | (1)–(6), (17)–(19) |
| `build_road`, `frenet`, `goal_at_range` | clothoid/arc road model, lane-frame projection, goal selection | Sect. 3, 7.1 |
| `simulate(road, v, method, ...)` | closed-loop simulation (`"none"`, `"reactive"`, `"proposed"`) with kinematic single-track model and rate-limited steering actuator | (21)–(27) |
| `metrics(log)` | comfort and safety metrics | Sect. 7.3 |
| `fig_*`, `main()` | figures, sweeps, ablation, export of `metrics.json` | Sect. 7 |

### Using the planner on its own

```python
import numpy as np
import smooth_lka_simulation as lka   # note: importing creates the output folder (LKA_OUT or ./figures)

v = 25.0                                    # speed [m/s]
kappa_lim = lka.P["a_lat_max"] / v**2       # comfort bound, Eq. (20)
path = lka.plan_bezier(x0=0.0, y0=0.0, th0=np.deg2rad(1.0),   # start pose (rear-axle centre)
                       xf=80.0, yf=-1.0, thf=0.0,             # goal pose on the lane centre
                       kappa_des=0.0, kappa_lim=kappa_lim, n=50)
print(path["b"], path["k0"], path["k_int"], path["comfort_ok"])
# -> b = 0.950, kappa0 = -1.23e-04 1/m, interval = (-9.68e-02, -1.23e-04), comfort_ok = True
# path["x"], path["y"], path["th"], path["s"], path["kappa"]: sampled path
# path["ctrl"]: Bézier control points in the planning frame
```

---

## 6. Main parameters

All parameters are in the dictionary `P` at the top of the script (SI units).

| Parameter | Value | Meaning |
|---|---|---|
| `l`, `w_v`, `w_l` | 2.8 m, 1.85 m, 3.6 m | wheelbase, vehicle width, lane width |
| `tau`, `phi_rate`, `phi_max` | 0.15 s, 0.06 rad/s, 0.5 rad | steering actuator time constant, rate and angle limits |
| `dt` | 0.02 s | simulation and planning cycle (50 Hz) |
| `a_lat_max` | 2.0 m/s² | comfort lateral-acceleration bound |
| `L_det` | 80 m | maximum trusted detection range |
| `d_margin` | 0.40 m | internal safety-boundary margin (vehicle edge to marking) |
| `T_prev` | 0.30 s | tracking preview |
| `adaptive_horizon` | 1 | robust horizon adaptation on (1) / off (0) |
| `rel_ey`, `rel_epsi`, `t_min_active` | 0.15 m, 0.4°, 1.0 s | hand-back conditions |
| `d_on`, `d_off`, `psi_rel`, `L_pd`, `a_lka` | 0.25 m, 0.55 m, 0.3°, 12 m, 3.0 m/s² | reactive baseline |
| `B_MIN`, `B_MAX` | 0.05, 0.95 | admissible range of the shape parameter b |

---

## 7. Modelling assumptions and limitations

- Kinematic single-track vehicle model at constant speed, with a first-order, rate-limited steering actuator.
- Ideal lane perception: the lane centre is known exactly, with no sensor noise or latency.
- For simplicity, the detection range is measured from the rear-axle centre (sensor position x<sub>s</sub> = y<sub>s</sub> = 0). A real sensor mounting offset only moves the goal a few metres along the lane.
- Open-loop driver models (curvature bias for drift, gain < 1 for understeer) that only provoke lane departures. Driver torque interaction is not modelled.

The results are intended to compare the decision and planning logic of the two LKA concepts. Validation on hardware-in-the-loop systems and vehicles is outside the scope of this code.

---

## 8. How to cite

If you use this code, please cite both the software (DOI) and the article:

```bibtex
@software{smooth_lka_simulation,
  author    = {[Author One] and [Author Two] and [Author Three]},
  title     = {Smooth Lane Keep Assist via Curvature-Constrained Cubic B{\'e}zier Path Planning: Simulation Code},
  year      = {[year]},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.24940744},
  url       = {https://doi.org/10.5281/zenodo.24940744}
}

@article{smooth_lka_article,
  author  = {[Author One] and [Author Two] and [Author Three]},
  title   = {Proactive and Smooth Lane Keeping Assistance via Curvature-Constrained Cubic B{\'e}zier Path Planning to the Lane Centre},
  journal = {International Journal of Intelligent Robotics and Applications},
  year    = {[year]},
  note    = {Submitted}
}
```

---

## 9. License

[To be defined, for example MIT, BSD-3-Clause or Apache-2.0, after approval by Valeo Intellectual Property. Add the corresponding `LICENSE` file before publishing.]

## 10. Contact

[Corresponding author name], Valeo, [City, Country]: [corresponding.author@valeo.com]

---

### Notes for the DOI deposit (remove before publishing)

- Replace every placeholder in square brackets (authors, year, license, contact) and the `XXXXXXX` DOI after Zenodo reserves it. Zenodo offers "Reserve DOI" before publishing.
- Recommended upload: `smooth_lka_simulation.py`, `README.md`, `LICENSE`, optionally `requirements.txt` and the generated `figures/` folder.
- Suggested Zenodo metadata: resource type *Software*; keywords *lane keeping assistance, Bézier curve, path planning, ride comfort, ADAS, simulation*; related identifier: *is supplement to* the article DOI once it is available.
- Obtain Valeo IP and publication approval before making the repository public.
