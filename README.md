# nav-fusion

A loosely-coupled GNSS/INS filter in Rust: a 15-state error-state Kalman filter
that blends 200 Hz inertial measurements with 5 Hz GNSS position and velocity
fixes, plus the simulation and analysis machinery needed to tell whether it
actually works.

I wrote this to understand error-state filters properly. Reading about them, the
thing that never quite landed was why you would bother splitting the state into
a nominal part and an error part, so I built one and instrumented it until the
answer was obvious.

![Ground track](docs/img/ground_track.png)

## What it does

The filter estimates position, velocity, attitude, and both IMU biases:

```
nominal state   p (3)   v (3)   q_nb (quaternion)   b_a (3)   b_g (3)
error state     dp(3)   dv(3)   dtheta(3)           db_a(3)   db_g(3)     = 15
```

The quaternion is carried in the nominal state and deliberately kept *out* of
the covariance. A unit quaternion has four components but only three degrees of
freedom, so a covariance defined over it is singular by construction. The error
state uses a 3-element rotation vector instead, and the two are tied together by
a retraction that applies the correction with the exponential map. The full
derivation, including the Jacobians and the covariance reset, is in
[docs/derivation.md](docs/derivation.md).

Also here: an analytic truth-trajectory generator (closed-form position, so
velocity and acceleration are differentiated by hand rather than integrated), a
sensor model with turn-on bias, bias random walk, and white noise, a chi-square
innovation gate, and NEES-based consistency analysis.

## Results

All numbers below are from a 300 s climbing figure eight, IMU at 200 Hz, GNSS at
5 Hz, with an industrial-grade MEMS error model (1.2 mm/s²/√Hz accelerometer,
0.2 mrad/s/√Hz gyro). Reproduce with `--seed 42`.

### Accuracy

| quantity | result |
| --- | --- |
| horizontal position RMSE | 0.307 m |
| vertical position RMSE | 0.370 m |
| velocity RMSE (N/E/D) | 0.034 / 0.029 / 0.011 m/s |
| roll / pitch RMSE | 0.081 / 0.068 deg |
| heading RMSE | 0.564 deg |

Across 100 seeds (`--monte-carlo 100 --seed 1000`) the mean horizontal RMSE is
0.262 m and the worst single run is
0.452 m. GNSS on its own, at 1.5 m per horizontal axis, would give about 2.1 m
— so fusing buys roughly a factor of eight, which is what you would hope for
when the inertial solution is smoothing 40 IMU samples between every fix.

![Position error with 3-sigma envelope](docs/img/position_error.png)

Both IMU biases converge from a zero initial guess in 40–60 s, once the pattern
has turned enough to separate them from attitude:

![Bias convergence](docs/img/bias_convergence.png)

### Dead reckoning through an outage

Withholding GNSS from 120 s to 180 s (`--outage 120:180`) leaves the filter
coasting on the IMU alone. Horizontal error grows to roughly 38 m by the end of
the 60 s gap and is pulled back within a couple of seconds of reacquisition.
Over 100 seeds (`--outage 120:180 --monte-carlo 100 --seed 4000`) the mean
horizontal RMSE for the whole run rises to 4.94 m, worst case 11.19 m.

![Dead reckoning through an outage](docs/img/outage.png)

The quadratic-looking growth is the expected signature: residual attitude error
tilts the gravity vector, that leaks into horizontal acceleration, and the error
integrates twice into position.

### Is the covariance believable?

RMSE says how close the estimate is. It says nothing about whether the filter
*knows* how close it is, which is what matters if anything downstream is going
to trust the covariance. So the filter also reports NEES, `e' P^-1 e`, which
should average to the state dimension:

![NEES](docs/img/nees.png)

Averaged over 100 seeds (`--monte-carlo 100 --seed 1000`), with the 95% band from
a chi-square test in brackets:

| block | ANEES (expect 3) | verdict |
| --- | --- | --- |
| position | 3.06 | consistent |
| velocity | 3.05 | consistent |
| attitude | 3.24 | consistent |
| accel bias | 3.33 | consistent |
| gyro bias | 3.83 | mildly overconfident |
| **full state** | **16.51** (expect 15, band 13.95–16.09) | marginally overconfident |

The full-state figure sits just outside the band, and the per-block breakdown
shows why: gyro bias is the culprit. It is the slowest state to become
observable, and the modelled bias random walk is small enough that the filter's
uncertainty in it shrinks faster than the estimate really improves. Everything
else is comfortably inside.

### Observability, and where it breaks

The interesting failure is what happens when the trajectory stops exciting the
states. Same filter, same noise, 100 seeds each, from seed bases 1000, 2000 and
3000 respectively:

| block | figure eight | parked | straight and level |
| --- | --- | --- | --- |
| position | 3.06 | 3.02 | 2.86 |
| velocity | 3.05 | 2.96 | 2.99 |
| attitude | 3.24 | **10.06** | **13.66** |
| accel bias | 3.33 | **7.75** | **8.79** |
| gyro bias | 3.83 | **4.53** | **5.17** |

Position and velocity stay consistent everywhere, because GNSS observes them
directly. Attitude and the biases fall apart. Sitting still or flying straight,
a small tilt error and a horizontal accelerometer bias produce an almost
identical signature, so only their combination is observable — but the
linearised covariance shrinks along the individual directions anyway. The filter
ends up more confident in its attitude than it has any right to be.

This is the well-known spurious-observability behaviour of a linearised filter
on a degenerate trajectory, not a coding mistake, and the heading sigma tells
the same story honestly enough: after 120 s it is under 2 degrees on the figure
eight and still above 5 degrees parked. It is pinned by a test
(`attitude_is_overconfident_when_parked`) so that if a future change fixes it,
the test fails and this section gets updated instead of quietly going stale.

### Speed

`cargo bench`, on a desktop x86-64:

| operation | time |
| --- | --- |
| propagate one IMU sample | 1.10 µs |
| GNSS update | 2.28 µs |
| replay 60 s at 200 Hz end to end | 13.6 ms |

At 200 Hz there are 5 ms between samples, so propagation uses about 0.02% of the
budget. The 15×15 covariance product dominates; there is a lot of room before
this needs sparse-block handling.

## Running it

Needs a Rust toolchain, 1.75 or newer.

```sh
cargo test                      # 59 unit tests, 12 integration tests
cargo bench                     # criterion benchmarks

# 300 s figure eight, write per-epoch CSV
cargo run --release --example run_sim -- --out results_figure_eight.csv

# with a GNSS outage
cargo run --release --example run_sim -- --outage 120:180 --out results_outage.csv

# consistency over many seeds (the tables above)
cargo run --release --example run_sim -- --monte-carlo 100 --seed 1000

# other trajectories
cargo run --release --example run_sim -- --scenario static --monte-carlo 100 --seed 2000
cargo run --release --example run_sim -- --scenario straight --monte-carlo 100 --seed 3000
```

Plots need numpy and matplotlib:

```sh
python scripts/plot_results.py
```

Using the library directly:

```rust
use nav_fusion::eskf::{Eskf, FilterConfig, GnssNoise, ImuNoise};
use nav_fusion::NavState;

let mut filter = Eskf::new(
    NavState::identity(),
    FilterConfig::default(),
    ImuNoise::default(),
);

filter.propagate(&imu_sample, dt);
let update = filter.update_gnss(&fix, &GnssNoise::default());
if !update.accepted {
    // gated out by the chi-square test
}
```

## Layout

```
src/eskf.rs             the filter: error state, Jacobians, GNSS update, reset
src/strapdown.rs        nominal IMU integration
src/attitude.rs         quaternion conventions and SO(3) helpers
src/sim/trajectory.rs   analytic truth trajectories
src/sim/sensors.rs      IMU and GNSS error models
src/metrics.rs          RMSE and NEES
examples/run_sim.rs     CLI driver, CSV output
tests/end_to_end.rs     scenario-level tests
benches/eskf.rs         criterion benchmarks
docs/derivation.md      the maths
```

The test I would point at first is
`eskf::tests::analytic_transition_matrix_matches_numerical`. It perturbs the
nominal state along each of the 15 error directions, pushes both the perturbed
and unperturbed states through the real nonlinear integrator, and differences
the results to build a numerical transition matrix, which then has to match the
analytic one. A sign error or a transposed block anywhere in the Jacobian fails
it immediately. No amount of end-to-end RMSE checking gives you that.

## Known limitations

- **Earth rotation and transport rate are ignored.** Fine for a few kilometres
  over a few minutes; wrong for anything long-range or high-latitude.
- **Flat-earth, constant gravity.** No WGS-84 ellipsoid, no gravity model, no
  geodetic conversion — everything is a local NED tangent plane.
- **GNSS noise is white.** Real fixes are time-correlated through the atmosphere
  and the satellite geometry, so the outage results here are optimistic about
  what the pre-outage state looks like.
- **Loosely coupled only.** Position and velocity in, not pseudoranges, so it
  cannot use a partial constellation. That is the case where tight coupling
  actually earns its complexity.
- **Attitude and bias covariance go overconfident on degenerate trajectories**,
  as measured above. An observability-constrained formulation would be the
  principled fix.
- **Simulation only.** It has never seen a real IMU, and the sensor model is
  certainly kinder than real hardware.

Things I would do next, roughly in order: floor the bias process noise and see
whether the gyro-bias ANEES comes into band; add a zero-velocity update for the
parked case, which should partly rescue the bias states; then replay a real
logged dataset and find out which of the assumptions above hurts most.

## References

- J. Solà, *Quaternion kinematics for the error-state Kalman filter*, 2017.
  The notation here follows this closely, including the reset step.
- P. Groves, *Principles of GNSS, Inertial, and Multisensor Integrated
  Navigation Systems*, 2nd ed. For the strapdown mechanisation and the
  loose-versus-tight coupling tradeoff.
- Y. Bar-Shalom, X. Li, T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, 2001. For NEES and the consistency tests.

## License

MIT
