//! Measurement and state types shared by the filter and the simulator.

use nalgebra::{UnitQuaternion, Vector3};

use crate::attitude;

/// Standard gravity, m/s^2.
///
/// The simulator works on a local tangent plane over a few kilometres, so a
/// constant gravity vector is good enough -- see the limitations section of the
/// README for what that costs.
pub const GRAVITY: f64 = 9.806_65;

/// Gravity in the NED navigation frame. Down is positive z.
#[inline]
pub fn gravity_ned() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, GRAVITY)
}

/// One inertial measurement, already corrected for nothing at all: this is the
/// raw output of the (simulated) IMU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuSample {
    /// Time of validity, seconds since the start of the run.
    pub t: f64,
    /// Specific force in the body frame, m/s^2. At rest and level this reads
    /// `(0, 0, -g)`: the accelerometer senses the reaction to gravity, not
    /// gravity itself.
    pub accel: Vector3<f64>,
    /// Angular rate in the body frame, rad/s.
    pub gyro: Vector3<f64>,
}

/// A loosely-coupled GNSS fix, already resolved to the local tangent plane.
///
/// Working with position/velocity rather than pseudoranges is what makes this
/// "loosely coupled". It keeps the measurement model linear, which is the whole
/// reason the observability story in `docs/derivation.md` is easy to state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GnssFix {
    pub t: f64,
    /// Position relative to the trajectory origin, NED, metres.
    pub pos_ned: Vector3<f64>,
    /// Velocity in the navigation frame, NED, m/s.
    pub vel_ned: Vector3<f64>,
}

/// The nominal navigation state.
///
/// Note what is *not* here: there is no covariance and no error term. The
/// quaternion is carried at full precision in this struct and the filter keeps
/// a separate 15-element error covariance that uses a 3-element rotation
/// vector for attitude. Putting the 4-element quaternion inside the covariance
/// would make it singular, because a unit quaternion only has three degrees of
/// freedom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavState {
    /// Position relative to the origin, NED, metres.
    pub pos: Vector3<f64>,
    /// Velocity in the navigation frame, NED, m/s.
    pub vel: Vector3<f64>,
    /// Attitude `q_nb`, body to navigation.
    pub att: UnitQuaternion<f64>,
    /// Accelerometer bias in the body frame, m/s^2.
    pub accel_bias: Vector3<f64>,
    /// Gyroscope bias in the body frame, rad/s.
    pub gyro_bias: Vector3<f64>,
}

impl NavState {
    /// At the origin, at rest, level, with no bias.
    pub fn identity() -> Self {
        Self {
            pos: Vector3::zeros(),
            vel: Vector3::zeros(),
            att: UnitQuaternion::identity(),
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
        }
    }

    /// (roll, pitch, yaw) in degrees, for logging and plots.
    pub fn euler_deg(&self) -> (f64, f64, f64) {
        let (r, p, y) = attitude::to_euler(&self.att);
        (r.to_degrees(), p.to_degrees(), y.to_degrees())
    }

    /// Ground speed, m/s.
    pub fn speed(&self) -> f64 {
        self.vel.norm()
    }
}

impl Default for NavState {
    fn default() -> Self {
        Self::identity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn gravity_points_down() {
        let g = gravity_ned();
        assert_relative_eq!(g.z, GRAVITY);
        assert_relative_eq!(g.x, 0.0);
        assert_relative_eq!(g.y, 0.0);
    }

    #[test]
    fn identity_state_is_at_rest() {
        let s = NavState::identity();
        assert_relative_eq!(s.speed(), 0.0);
        let (r, p, y) = s.euler_deg();
        assert_relative_eq!(r, 0.0);
        assert_relative_eq!(p, 0.0);
        assert_relative_eq!(y, 0.0);
    }

    #[test]
    fn euler_deg_reports_degrees() {
        let mut s = NavState::identity();
        s.att = attitude::from_euler(0.0, 0.0, std::f64::consts::FRAC_PI_2);
        let (_, _, yaw) = s.euler_deg();
        assert_relative_eq!(yaw, 90.0, epsilon = 1e-9);
    }
}
