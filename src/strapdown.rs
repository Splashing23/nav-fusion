//! Nominal strapdown integration.
//!
//! This is the dead-reckoning half of the filter: it moves the nominal state
//! forward using the IMU alone, with no notion of uncertainty. All of the
//! covariance bookkeeping lives in [`crate::eskf`].

use crate::attitude::exp_so3;
use crate::types::{gravity_ned, ImuSample, NavState};

/// Advance the nominal state across one IMU interval of length `dt`.
///
/// The accelerometer and gyro are corrected with the current bias estimates
/// first. Attitude is advanced with the exact exponential map of the body-frame
/// rotation increment, and the specific force is rotated with the *midpoint*
/// attitude rather than the attitude at the start of the interval. That midpoint
/// evaluation is what keeps velocity second-order accurate; using the leading
/// attitude instead leaves a first-order error that shows up as a slow heading
/// dependent velocity drift during sustained turns.
///
/// Bias states are constant under nominal propagation -- they only move when a
/// GNSS update injects a correction.
pub fn propagate(state: &NavState, imu: &ImuSample, dt: f64) -> NavState {
    let omega = imu.gyro - state.gyro_bias;
    let accel_b = imu.accel - state.accel_bias;

    let att_mid = state.att * exp_so3(&(omega * (0.5 * dt)));
    let mut att_next = state.att * exp_so3(&(omega * dt));

    // Quaternion products do not renormalise, and the round-off accumulates:
    // over a 1000 s run at 200 Hz the norm drifts off unity by a few parts in
    // 1e12. Harmless for the rotation itself, but the covariance code assumes a
    // genuinely unit quaternion, so pay the one sqrt per step and stay exact.
    att_next.renormalize();

    // Specific force plus gravity gives the inertial acceleration in NED.
    let accel_n = att_mid * accel_b + gravity_ned();

    NavState {
        pos: state.pos + state.vel * dt + accel_n * (0.5 * dt * dt),
        vel: state.vel + accel_n * dt,
        att: att_next,
        accel_bias: state.accel_bias,
        gyro_bias: state.gyro_bias,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attitude;
    use crate::types::GRAVITY;
    use approx::assert_relative_eq;
    use nalgebra::Vector3;

    fn at_rest_sample(t: f64) -> ImuSample {
        // Level and stationary: the accelerometer senses the reaction to
        // gravity, which in a z-down body frame is -g.
        ImuSample {
            t,
            accel: Vector3::new(0.0, 0.0, -GRAVITY),
            gyro: Vector3::zeros(),
        }
    }

    #[test]
    fn stationary_state_does_not_move() {
        let mut s = NavState::identity();
        for i in 0..1000 {
            s = propagate(&s, &at_rest_sample(i as f64 * 0.005), 0.005);
        }
        assert_relative_eq!(s.pos, Vector3::zeros(), epsilon = 1e-12);
        assert_relative_eq!(s.vel, Vector3::zeros(), epsilon = 1e-12);
    }

    #[test]
    fn free_fall_matches_closed_form() {
        // Zero specific force means the only acceleration is gravity.
        let mut s = NavState::identity();
        let dt = 0.005;
        let n = 400;
        let imu = ImuSample {
            t: 0.0,
            accel: Vector3::zeros(),
            gyro: Vector3::zeros(),
        };
        for _ in 0..n {
            s = propagate(&s, &imu, dt);
        }
        let t = dt * n as f64;
        assert_relative_eq!(s.pos.z, 0.5 * GRAVITY * t * t, epsilon = 1e-9);
        assert_relative_eq!(s.vel.z, GRAVITY * t, epsilon = 1e-9);
    }

    #[test]
    fn constant_yaw_rate_integrates_to_expected_heading() {
        let mut s = NavState::identity();
        let rate = 0.2; // rad/s about body z
        let dt = 0.005;
        let n = 1000;
        let imu = ImuSample {
            t: 0.0,
            accel: Vector3::new(0.0, 0.0, -GRAVITY),
            gyro: Vector3::new(0.0, 0.0, rate),
        };
        for _ in 0..n {
            s = propagate(&s, &imu, dt);
        }
        let (_, _, yaw) = attitude::to_euler(&s.att);
        assert_relative_eq!(yaw, rate * dt * n as f64, epsilon = 1e-9);
    }

    #[test]
    fn gyro_bias_is_removed_before_integration() {
        let mut s = NavState::identity();
        s.gyro_bias = Vector3::new(0.0, 0.0, 0.05);
        let imu = ImuSample {
            t: 0.0,
            accel: Vector3::new(0.0, 0.0, -GRAVITY),
            // Measured rate equals the bias, so the true rate is zero.
            gyro: Vector3::new(0.0, 0.0, 0.05),
        };
        for _ in 0..500 {
            s = propagate(&s, &imu, 0.005);
        }
        let (_, _, yaw) = attitude::to_euler(&s.att);
        assert_relative_eq!(yaw, 0.0, epsilon = 1e-12);
    }

    #[test]
    fn accel_bias_is_removed_before_integration() {
        let mut s = NavState::identity();
        s.accel_bias = Vector3::new(0.3, -0.2, 0.0);
        let imu = ImuSample {
            t: 0.0,
            accel: Vector3::new(0.3, -0.2, -GRAVITY),
            gyro: Vector3::zeros(),
        };
        for _ in 0..500 {
            s = propagate(&s, &imu, 0.005);
        }
        assert_relative_eq!(s.vel, Vector3::zeros(), epsilon = 1e-12);
    }

    #[test]
    fn biases_are_untouched_by_propagation() {
        let mut s = NavState::identity();
        s.accel_bias = Vector3::new(0.01, 0.02, 0.03);
        s.gyro_bias = Vector3::new(1e-3, -2e-3, 5e-4);
        let out = propagate(&s, &at_rest_sample(0.0), 0.005);
        assert_eq!(out.accel_bias, s.accel_bias);
        assert_eq!(out.gyro_bias, s.gyro_bias);
    }

    #[test]
    fn attitude_stays_normalised_over_a_long_run() {
        let mut s = NavState::identity();
        let imu = ImuSample {
            t: 0.0,
            accel: Vector3::new(0.1, 0.2, -GRAVITY),
            gyro: Vector3::new(0.3, -0.2, 0.15),
        };
        for _ in 0..200_000 {
            s = propagate(&s, &imu, 0.005);
        }
        assert_relative_eq!(s.att.quaternion().norm(), 1.0, epsilon = 1e-12);
    }
}
