//! Scenario-level tests driving the filter through the public API.
//!
//! The unit tests inside `src/` check the maths. These check the claims the
//! README makes: that fusing actually beats the raw GNSS, that the biases
//! converge, that dead reckoning degrades gracefully, and that the covariance
//! can be believed when the trajectory excites the states.
//!
//! Durations are kept short because integration tests run unoptimised.

use nalgebra::Vector3;
use nav_fusion::eskf::{Eskf, FilterConfig, ImuNoise};
use nav_fusion::metrics::{anees_bounds, ErrorStats};
use nav_fusion::sim::{Scenario, SensorNoise, SensorSim};
use nav_fusion::types::{GnssFix, NavState};

/// Fly a scenario and return the filter and the accumulated statistics.
fn fly(scenario: &Scenario, seed: u64) -> (Eskf, ErrorStats) {
    let cfg = FilterConfig::default();
    let noise = SensorNoise::default();
    let mut sim = SensorSim::new(scenario, noise, seed);
    let init = sim.sample_initial_state(&cfg);
    let mut filter = Eskf::new(init, cfg, ImuNoise::default());
    let mut stats = ErrorStats::new();

    for step in sim.run() {
        filter.propagate(&step.imu, step.dt);
        if let Some(fix) = step.gnss {
            filter.update_gnss(&fix, &noise.gnss);
        }
        stats.push(&filter, &step.truth_state());
    }
    (filter, stats)
}

#[test]
fn fusion_beats_raw_gnss_on_position() {
    let scenario = Scenario::figure_eight(60.0);
    let noise = SensorNoise::default();

    // What the receiver alone would give: every fix taken at face value.
    let mut sim = SensorSim::new(&scenario, noise, 7);
    let mut gnss_sq = 0.0;
    let mut gnss_n = 0;
    for step in sim.run() {
        if let Some(fix) = step.gnss {
            let e = fix.pos_ned - step.truth.pos;
            gnss_sq += e.x * e.x + e.y * e.y;
            gnss_n += 1;
        }
    }
    let gnss_rmse = (gnss_sq / gnss_n as f64).sqrt();

    let (_, stats) = fly(&scenario, 7);
    let fused_rmse = stats.horizontal_pos_rmse();

    assert!(
        fused_rmse < 0.5 * gnss_rmse,
        "fusing should comfortably beat raw GNSS: fused {fused_rmse:.3} m vs gnss {gnss_rmse:.3} m"
    );
}

#[test]
fn biases_converge_on_an_exciting_trajectory() {
    let scenario = Scenario::figure_eight(120.0);
    let (filter, _) = fly(&scenario, 11);
    let cfg = FilterConfig::default();

    // The bias uncertainty should have come down substantially from where it
    // started -- that is the filter actually learning the IMU.
    let ba_sigma = filter.covariance()[(9, 9)].sqrt();
    let bg_sigma = filter.covariance()[(12, 12)].sqrt();
    assert!(
        ba_sigma < 0.5 * cfg.init_accel_bias_sigma.x,
        "accel bias sigma barely moved: {ba_sigma:.4}"
    );
    assert!(
        bg_sigma < 0.5 * cfg.init_gyro_bias_sigma.x,
        "gyro bias sigma barely moved: {bg_sigma:.2e}"
    );
}

#[test]
fn bias_estimates_approach_the_true_values() {
    let scenario = Scenario::figure_eight(180.0);
    let noise = SensorNoise::default();
    let cfg = FilterConfig::default();
    let mut sim = SensorSim::new(&scenario, noise, 13);
    let (true_ba, _) = sim.initial_biases();
    let init = sim.sample_initial_state(&cfg);
    let mut filter = Eskf::new(init, cfg, ImuNoise::default());

    for step in sim.run() {
        filter.propagate(&step.imu, step.dt);
        if let Some(fix) = step.gnss {
            filter.update_gnss(&fix, &noise.gnss);
        }
    }

    // The estimate starts at zero, so any real convergence means the remaining
    // error is smaller than the bias itself.
    let err = (filter.state().accel_bias - true_ba).norm();
    assert!(
        err < true_ba.norm(),
        "accel bias estimate no better than the initial guess: err {err:.4} vs bias {:.4}",
        true_ba.norm()
    );
}

#[test]
fn heading_becomes_observable_only_when_manoeuvring() {
    let (moving, _) = fly(&Scenario::figure_eight(120.0), 21);
    let (parked, _) = fly(&Scenario::static_hold(120.0), 21);

    let moving_yaw_sigma = moving.att_sigma().z.to_degrees();
    let parked_yaw_sigma = parked.att_sigma().z.to_degrees();

    assert!(
        moving_yaw_sigma < 2.0,
        "manoeuvring should pin down heading, got {moving_yaw_sigma:.2} deg"
    );
    assert!(
        parked_yaw_sigma > 5.0,
        "heading is unobservable at rest and should stay loose, got {parked_yaw_sigma:.2} deg"
    );
    assert!(parked_yaw_sigma > 3.0 * moving_yaw_sigma);
}

#[test]
fn position_uncertainty_grows_during_an_outage_and_recovers_after() {
    let scenario = Scenario::figure_eight(180.0).with_outage(60.0, 120.0);
    let cfg = FilterConfig::default();
    let noise = SensorNoise::default();
    let mut sim = SensorSim::new(&scenario, noise, 31);
    let init = sim.sample_initial_state(&cfg);
    let mut filter = Eskf::new(init, cfg, ImuNoise::default());

    let mut before = 0.0;
    let mut peak = 0.0f64;
    let mut after = 0.0;

    for step in sim.run() {
        filter.propagate(&step.imu, step.dt);
        if let Some(fix) = step.gnss {
            filter.update_gnss(&fix, &noise.gnss);
        }
        let sigma = filter.pos_sigma().x;
        if step.t < 59.0 {
            before = sigma;
        }
        if step.t > 60.0 && step.t < 120.0 {
            peak = peak.max(sigma);
        }
        if step.t > 179.0 {
            after = sigma;
        }
    }

    assert!(
        peak > 3.0 * before,
        "dead reckoning should visibly inflate position sigma: before {before:.3} peak {peak:.3}"
    );
    assert!(
        after < 2.0 * before,
        "sigma should recover once fixes return: before {before:.3} after {after:.3}"
    );
}

#[test]
fn an_injected_outlier_is_gated_out() {
    let scenario = Scenario::figure_eight(30.0);
    let cfg = FilterConfig::default();
    let noise = SensorNoise::default();
    let mut sim = SensorSim::new(&scenario, noise, 41);
    let init = sim.sample_initial_state(&cfg);
    let mut filter = Eskf::new(init, cfg, ImuNoise::default());

    // Let the filter settle first, otherwise the initial covariance is loose
    // enough that a large jump is not actually improbable.
    let steps = sim.run();
    for step in steps.iter().take_while(|s| s.t < 20.0) {
        filter.propagate(&step.imu, step.dt);
        if let Some(fix) = step.gnss {
            filter.update_gnss(&fix, &noise.gnss);
        }
    }

    let before = *filter.state();
    let outlier = GnssFix {
        t: 20.0,
        pos_ned: before.pos + Vector3::new(400.0, -250.0, 60.0),
        vel_ned: before.vel,
    };
    let out = filter.update_gnss(&outlier, &noise.gnss);

    assert!(!out.accepted, "a 400 m jump should not pass the gate");
    assert_eq!(filter.state().pos, before.pos);
}

#[test]
fn position_is_statistically_consistent_over_many_seeds() {
    let scenario = Scenario::figure_eight(60.0);
    let runs = 12;
    let mut pos_sum = 0.0;
    for i in 0..runs {
        let (_, stats) = fly(&scenario, 500 + i as u64);
        pos_sum += stats.mean_position_nees();
    }
    let anees = pos_sum / runs as f64;
    let (lo, hi) = anees_bounds(3, runs);
    assert!(
        anees > lo && anees < hi,
        "position ANEES {anees:.2} outside 95% band [{lo:.2}, {hi:.2}]"
    );
}

/// The unobservable-state overconfidence documented in the README. Pinned as a
/// test so that if a future change fixes it, this fails and the claim gets
/// updated rather than quietly going stale.
#[test]
fn attitude_is_overconfident_when_parked() {
    let scenario = Scenario::static_hold(60.0);
    let runs = 8;
    let mut att_sum = 0.0;
    for i in 0..runs {
        let (_, stats) = fly(&scenario, 700 + i as u64);
        att_sum += stats.mean_block_nees()[2];
    }
    let anees = att_sum / runs as f64;
    let (_, hi) = anees_bounds(3, runs);
    assert!(
        anees > hi,
        "expected attitude ANEES above {hi:.2} with no excitation, got {anees:.2}"
    );
}

#[test]
fn a_run_is_reproducible_from_its_seed() {
    let scenario = Scenario::figure_eight(30.0);
    let (a, _) = fly(&scenario, 77);
    let (b, _) = fly(&scenario, 77);
    assert_eq!(a.state().pos, b.state().pos);
    assert_eq!(a.state().vel, b.state().vel);
    assert_eq!(a.state().accel_bias, b.state().accel_bias);
}

#[test]
fn different_seeds_diverge() {
    let scenario = Scenario::figure_eight(30.0);
    let (a, _) = fly(&scenario, 81);
    let (b, _) = fly(&scenario, 82);
    assert_ne!(a.state().pos, b.state().pos);
}

#[test]
fn filter_survives_a_long_run_without_losing_the_covariance() {
    let (filter, stats) = fly(&Scenario::figure_eight(240.0), 91);
    assert!(filter.covariance().cholesky().is_some());
    assert!(stats.horizontal_pos_rmse().is_finite());
    assert!(stats.horizontal_pos_rmse() < 5.0);
    assert!((filter.state().att.quaternion().norm() - 1.0).abs() < 1e-12);
}

#[test]
fn starting_from_a_deliberately_bad_state_still_converges() {
    let scenario = Scenario::figure_eight(120.0);
    let cfg = FilterConfig::default();
    let noise = SensorNoise::default();
    let mut sim = SensorSim::new(&scenario, noise, 101);

    // 50 m off, 5 m/s off, 30 degrees of heading error -- well outside the
    // initial covariance the filter is told about.
    let truth = scenario.truth_at(0.0);
    let bad = NavState {
        pos: truth.pos + Vector3::new(50.0, -40.0, 20.0),
        vel: truth.vel + Vector3::new(5.0, -3.0, 1.0),
        att: truth.att * nav_fusion::attitude::exp_so3(&Vector3::new(0.0, 0.0, 0.52)),
        accel_bias: Vector3::zeros(),
        gyro_bias: Vector3::zeros(),
    };
    let mut filter = Eskf::new(bad, cfg, ImuNoise::default());

    let mut late = ErrorStats::new();
    for step in sim.run() {
        filter.propagate(&step.imu, step.dt);
        if let Some(fix) = step.gnss {
            filter.update_gnss(&fix, &noise.gnss);
        }
        // Only score the last third, after the transient has washed out.
        if step.t > 80.0 {
            late.push(&filter, &step.truth_state());
        }
    }

    assert!(
        late.horizontal_pos_rmse() < 1.0,
        "should recover from a bad start, steady-state RMSE {:.3} m",
        late.horizontal_pos_rmse()
    );
}
