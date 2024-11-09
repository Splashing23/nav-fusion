//! Attitude helpers used by the filter and the simulator.
//!
//! # Conventions
//!
//! Every quaternion in this crate is `q_nb`: the rotation that takes a vector
//! expressed in the **body** frame into the **NED navigation** frame.
//!
//! ```text
//! v_n = q_nb * v_b
//! ```
//!
//! Body axes are x-forward, y-right, z-down. The navigation frame is a local
//! tangent plane with x-north, y-east, z-down, so gravity is `+z`.
//!
//! Euler angles are the aerospace 3-2-1 sequence (yaw about z, then pitch
//! about y, then roll about x). They only show up when a trajectory is being
//! specified or when results are reported -- the filter never uses them.

use nalgebra::{Matrix3, UnitQuaternion, Vector3};

/// Skew-symmetric matrix with `skew(a) * b == a.cross(&b)`.
///
/// `nalgebra` spells this `cross_matrix`, but the filter derivation is written
/// in terms of `[a]_x` so the shorter name keeps `eskf.rs` readable.
#[inline]
pub fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    v.cross_matrix()
}

/// SO(3) exponential: rotation vector (axis * angle, radians) to quaternion.
///
/// `UnitQuaternion::from_scaled_axis` already handles the small-angle case
/// without dividing by zero, so this is just a named wrapper that makes the
/// error-state code read like the derivation in `docs/derivation.md`.
#[inline]
pub fn exp_so3(phi: &Vector3<f64>) -> UnitQuaternion<f64> {
    UnitQuaternion::from_scaled_axis(*phi)
}

/// SO(3) logarithm: the inverse of [`exp_so3`], returned as a rotation vector.
///
/// The result is always in `[0, pi]` in magnitude because the quaternion and
/// its negation describe the same rotation.
#[inline]
pub fn log_so3(q: &UnitQuaternion<f64>) -> Vector3<f64> {
    q.scaled_axis()
}

/// Rotation vector taking `estimate` onto `truth`, expressed in the body frame.
///
/// This is the quantity the attitude RMSE is computed over. Using the full log
/// map rather than differencing Euler angles avoids the gimbal-lock artifacts
/// that show up when the trajectory pitches hard.
pub fn attitude_error(estimate: &UnitQuaternion<f64>, truth: &UnitQuaternion<f64>) -> Vector3<f64> {
    log_so3(&(estimate.inverse() * truth))
}

/// Build `q_nb` from roll/pitch/yaw in radians (3-2-1 sequence).
#[inline]
pub fn from_euler(roll: f64, pitch: f64, yaw: f64) -> UnitQuaternion<f64> {
    UnitQuaternion::from_euler_angles(roll, pitch, yaw)
}

/// Decompose `q_nb` into (roll, pitch, yaw) in radians.
#[inline]
pub fn to_euler(q: &UnitQuaternion<f64>) -> (f64, f64, f64) {
    q.euler_angles()
}

/// Wrap an angle to `(-pi, pi]`.
pub fn wrap_pi(a: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut x = a % two_pi;
    if x > std::f64::consts::PI {
        x -= two_pi;
    } else if x <= -std::f64::consts::PI {
        x += two_pi;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn skew_matches_cross_product() {
        let a = Vector3::new(0.3, -1.2, 0.75);
        let b = Vector3::new(-2.0, 0.4, 1.1);
        assert_relative_eq!(skew(&a) * b, a.cross(&b), epsilon = 1e-15);
    }

    #[test]
    fn skew_is_antisymmetric() {
        let a = Vector3::new(1.0, 2.0, 3.0);
        let s = skew(&a);
        assert_relative_eq!(s + s.transpose(), Matrix3::zeros(), epsilon = 1e-15);
    }

    #[test]
    fn exp_log_round_trip() {
        for phi in [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1e-9, -2e-9, 5e-10),
            Vector3::new(0.1, -0.2, 0.3),
            Vector3::new(1.7, 0.4, -0.9),
        ] {
            let back = log_so3(&exp_so3(&phi));
            assert_relative_eq!(back, phi, epsilon = 1e-12);
        }
    }

    #[test]
    fn yaw_rotates_north_to_east() {
        // A 90 deg yaw should take body-x (forward) onto navigation-y (east).
        let q = from_euler(0.0, 0.0, FRAC_PI_2);
        let v_n = q * Vector3::x();
        assert_relative_eq!(v_n, Vector3::y(), epsilon = 1e-12);
    }

    #[test]
    fn level_body_sees_gravity_on_z() {
        // With the vehicle level, the navigation-frame gravity vector maps
        // straight onto the body z axis.
        let q = from_euler(0.0, 0.0, 0.9);
        let g_b = q.inverse() * Vector3::new(0.0, 0.0, 9.80665);
        assert_relative_eq!(g_b, Vector3::new(0.0, 0.0, 9.80665), epsilon = 1e-12);
    }

    #[test]
    fn euler_round_trip() {
        let (r, p, y) = (0.21, -0.42, 2.1);
        let (r2, p2, y2) = to_euler(&from_euler(r, p, y));
        assert_relative_eq!(r, r2, epsilon = 1e-12);
        assert_relative_eq!(p, p2, epsilon = 1e-12);
        assert_relative_eq!(y, y2, epsilon = 1e-12);
    }

    #[test]
    fn attitude_error_is_zero_for_identical_attitude() {
        let q = from_euler(0.1, 0.2, 0.3);
        assert_relative_eq!(attitude_error(&q, &q), Vector3::zeros(), epsilon = 1e-14);
    }

    #[test]
    fn attitude_error_recovers_small_perturbation() {
        let q = from_euler(0.1, -0.3, 1.2);
        let dtheta = Vector3::new(1e-3, -2e-3, 5e-4);
        let perturbed = q * exp_so3(&dtheta);
        assert_relative_eq!(attitude_error(&q, &perturbed), dtheta, epsilon = 1e-9);
    }

    #[test]
    fn wrap_pi_handles_boundaries() {
        use std::f64::consts::PI;
        assert_relative_eq!(wrap_pi(0.0), 0.0);
        assert_relative_eq!(wrap_pi(PI), PI);
        assert_relative_eq!(wrap_pi(-PI), PI);
        assert_relative_eq!(wrap_pi(3.0 * PI), PI);
        assert_relative_eq!(wrap_pi(1.5 * PI), -0.5 * PI, epsilon = 1e-12);
    }
}
