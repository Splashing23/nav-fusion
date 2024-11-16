//! Analytic truth trajectories.
//!
//! Position is defined in closed form, so velocity and acceleration come from
//! differentiating by hand rather than from an integrator. That matters: if the
//! truth were produced by numerical integration, the filter would be compared
//! against something with its own accumulating error and the RMSE numbers would
//! be measuring the wrong thing.
//!
//! Attitude is derived from the velocity and acceleration -- heading from the
//! ground track, pitch from the climb angle, roll from the coordinated-turn
//! condition. Body rates are the one quantity taken numerically, by central
//! differencing the analytic attitude; doing that symbolically is a page of
//! algebra for an answer already good to about 1e-9 rad/s.

use nalgebra::{UnitQuaternion, Vector3};

use crate::attitude::{from_euler, log_so3};
use crate::types::{gravity_ned, GRAVITY};

/// Step used for the central difference that produces body rates.
const RATE_DIFF_STEP: f64 = 1e-3;

/// Shape of the truth trajectory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrajectoryKind {
    /// Parked. Useful because heading is *unobservable* here: nothing in the
    /// measurements distinguishes one yaw from another, so the filter should
    /// report a heading sigma that never shrinks.
    Static {
        /// Fixed heading, radians.
        yaw: f64,
    },
    /// Constant velocity due north. Accelerometer bias on the horizontal axes
    /// stays poorly observable because attitude never changes.
    StraightAndLevel {
        /// Ground speed, m/s.
        speed: f64,
    },
    /// A climbing figure eight. The sustained turns and the speed variation
    /// along the path excite heading and the bias states, which is what makes
    /// this the interesting case.
    FigureEight {
        /// Half-width of the pattern, metres.
        radius: f64,
        /// Time to complete one full figure, seconds.
        period: f64,
        /// Positive climbs, m/s.
        climb_rate: f64,
    },
}

/// The truth at one instant, including the noise-free IMU output that a perfect
/// sensor riding this trajectory would produce.
#[derive(Debug, Clone, Copy)]
pub struct TruthSample {
    pub t: f64,
    pub pos: Vector3<f64>,
    pub vel: Vector3<f64>,
    pub att: UnitQuaternion<f64>,
    /// Ideal specific force in the body frame, m/s^2.
    pub accel_b: Vector3<f64>,
    /// Ideal angular rate in the body frame, rad/s.
    pub gyro_b: Vector3<f64>,
}

/// A trajectory plus the sampling rates used to walk it.
#[derive(Debug, Clone, Copy)]
pub struct Scenario {
    pub kind: TrajectoryKind,
    /// Run length, seconds.
    pub duration: f64,
    /// IMU sample rate, Hz.
    pub imu_rate: f64,
    /// GNSS fix rate, Hz.
    pub gnss_rate: f64,
    /// Optional `(start, end)` window during which GNSS is withheld.
    pub gnss_outage: Option<(f64, f64)>,
    /// Starting height above the origin, metres (positive up).
    pub initial_altitude: f64,
}

impl Scenario {
    /// Climbing figure eight: the default demonstration case.
    pub fn figure_eight(duration: f64) -> Self {
        Self {
            kind: TrajectoryKind::FigureEight {
                radius: 400.0,
                period: 120.0,
                climb_rate: 0.5,
            },
            duration,
            imu_rate: 200.0,
            gnss_rate: 5.0,
            gnss_outage: None,
            initial_altitude: 300.0,
        }
    }

    /// Stationary hold.
    pub fn static_hold(duration: f64) -> Self {
        Self {
            kind: TrajectoryKind::Static { yaw: 0.7 },
            duration,
            imu_rate: 200.0,
            gnss_rate: 5.0,
            gnss_outage: None,
            initial_altitude: 0.0,
        }
    }

    /// Constant velocity, straight and level.
    pub fn straight_and_level(duration: f64, speed: f64) -> Self {
        Self {
            kind: TrajectoryKind::StraightAndLevel { speed },
            duration,
            imu_rate: 200.0,
            gnss_rate: 5.0,
            gnss_outage: None,
            initial_altitude: 100.0,
        }
    }

    /// Withhold GNSS between `start` and `end` seconds.
    pub fn with_outage(mut self, start: f64, end: f64) -> Self {
        self.gnss_outage = Some((start, end));
        self
    }

    /// True whenever GNSS is available at time `t`.
    pub fn gnss_available(&self, t: f64) -> bool {
        match self.gnss_outage {
            Some((a, b)) => !(t >= a && t <= b),
            None => true,
        }
    }

    /// Position in NED at time `t`.
    pub fn position(&self, t: f64) -> Vector3<f64> {
        let down0 = -self.initial_altitude;
        match self.kind {
            TrajectoryKind::Static { .. } => Vector3::new(0.0, 0.0, down0),
            TrajectoryKind::StraightAndLevel { speed } => Vector3::new(speed * t, 0.0, down0),
            TrajectoryKind::FigureEight {
                radius,
                period,
                climb_rate,
            } => {
                let w = 2.0 * std::f64::consts::PI / period;
                Vector3::new(
                    radius * (w * t).sin(),
                    0.5 * radius * (2.0 * w * t).sin(),
                    down0 - climb_rate * t,
                )
            }
        }
    }

    /// Velocity in NED at time `t`, differentiated analytically.
    pub fn velocity(&self, t: f64) -> Vector3<f64> {
        match self.kind {
            TrajectoryKind::Static { .. } => Vector3::zeros(),
            TrajectoryKind::StraightAndLevel { speed } => Vector3::new(speed, 0.0, 0.0),
            TrajectoryKind::FigureEight {
                radius,
                period,
                climb_rate,
            } => {
                let w = 2.0 * std::f64::consts::PI / period;
                Vector3::new(
                    radius * w * (w * t).cos(),
                    radius * w * (2.0 * w * t).cos(),
                    -climb_rate,
                )
            }
        }
    }

    /// Acceleration in NED at time `t`, differentiated analytically.
    pub fn acceleration(&self, t: f64) -> Vector3<f64> {
        match self.kind {
            TrajectoryKind::Static { .. } | TrajectoryKind::StraightAndLevel { .. } => {
                Vector3::zeros()
            }
            TrajectoryKind::FigureEight { radius, period, .. } => {
                let w = 2.0 * std::f64::consts::PI / period;
                Vector3::new(
                    -radius * w * w * (w * t).sin(),
                    -2.0 * radius * w * w * (2.0 * w * t).sin(),
                    0.0,
                )
            }
        }
    }

    /// Attitude `q_nb` at time `t`.
    ///
    /// Heading follows the ground track and pitch follows the climb angle. Roll
    /// comes from the coordinated-turn condition: the bank angle that puts the
    /// lift vector in the plane of the specific force, `tan(phi) = a_lat / g`.
    pub fn attitude(&self, t: f64) -> UnitQuaternion<f64> {
        if let TrajectoryKind::Static { yaw } = self.kind {
            return from_euler(0.0, 0.0, yaw);
        }

        let v = self.velocity(t);
        let a = self.acceleration(t);
        let ground_speed = (v.x * v.x + v.y * v.y).sqrt();

        // Degenerate case: with no ground track there is no heading to derive.
        if ground_speed < 1e-9 {
            return UnitQuaternion::identity();
        }

        let yaw = v.y.atan2(v.x);
        let pitch = (-v.z).atan2(ground_speed);

        // Lateral acceleration is the horizontal acceleration component normal
        // to the ground track, signed positive to the right of travel.
        let a_lat = (v.x * a.y - v.y * a.x) / ground_speed;
        let roll = (a_lat / GRAVITY).atan();

        from_euler(roll, pitch, yaw)
    }

    /// Body-frame angular rate at time `t`, by central difference of
    /// [`Scenario::attitude`].
    pub fn angular_rate(&self, t: f64) -> Vector3<f64> {
        let h = RATE_DIFF_STEP;
        let q_prev = self.attitude(t - h);
        let q_next = self.attitude(t + h);
        log_so3(&(q_prev.inverse() * q_next)) / (2.0 * h)
    }

    /// Ideal specific force in the body frame at time `t`.
    ///
    /// From `a_n = R f_b + g_n`, so `f_b = R' (a_n - g_n)`. At rest and level
    /// this is `(0, 0, -g)`.
    pub fn specific_force(&self, t: f64) -> Vector3<f64> {
        let a_n = self.acceleration(t);
        self.attitude(t).inverse() * (a_n - gravity_ned())
    }

    /// Everything about the truth at time `t`.
    pub fn truth_at(&self, t: f64) -> TruthSample {
        TruthSample {
            t,
            pos: self.position(t),
            vel: self.velocity(t),
            att: self.attitude(t),
            accel_b: self.specific_force(t),
            gyro_b: self.angular_rate(t),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attitude::to_euler;
    use approx::assert_relative_eq;

    /// Central-difference the analytic position and check it against the
    /// analytic velocity. Guards against a dropped chain-rule factor, which is
    /// exactly the kind of mistake that would silently bias every RMSE number.
    #[test]
    fn analytic_velocity_matches_differentiated_position() {
        let s = Scenario::figure_eight(120.0);
        let h = 1e-5;
        for i in 0..40 {
            let t = i as f64 * 3.0;
            let numeric = (s.position(t + h) - s.position(t - h)) / (2.0 * h);
            assert_relative_eq!(numeric, s.velocity(t), epsilon = 1e-6);
        }
    }

    #[test]
    fn analytic_acceleration_matches_differentiated_velocity() {
        let s = Scenario::figure_eight(120.0);
        let h = 1e-5;
        for i in 0..40 {
            let t = i as f64 * 3.0;
            let numeric = (s.velocity(t + h) - s.velocity(t - h)) / (2.0 * h);
            assert_relative_eq!(numeric, s.acceleration(t), epsilon = 1e-6);
        }
    }

    #[test]
    fn static_scenario_is_level_and_still() {
        let s = Scenario::static_hold(10.0);
        assert_relative_eq!(s.velocity(4.0), Vector3::zeros());
        assert_relative_eq!(s.angular_rate(4.0), Vector3::zeros(), epsilon = 1e-9);
        assert_relative_eq!(
            s.specific_force(4.0),
            Vector3::new(0.0, 0.0, -GRAVITY),
            epsilon = 1e-12
        );
        let (roll, pitch, yaw) = to_euler(&s.attitude(4.0));
        assert_relative_eq!(roll, 0.0, epsilon = 1e-12);
        assert_relative_eq!(pitch, 0.0, epsilon = 1e-12);
        assert_relative_eq!(yaw, 0.7, epsilon = 1e-12);
    }

    #[test]
    fn straight_and_level_has_no_rotation() {
        let s = Scenario::straight_and_level(60.0, 50.0);
        assert_relative_eq!(s.angular_rate(20.0), Vector3::zeros(), epsilon = 1e-9);
        let (roll, pitch, yaw) = to_euler(&s.attitude(20.0));
        assert_relative_eq!(roll, 0.0, epsilon = 1e-12);
        assert_relative_eq!(pitch, 0.0, epsilon = 1e-12);
        assert_relative_eq!(yaw, 0.0, epsilon = 1e-12);
    }

    #[test]
    fn figure_eight_climbs() {
        let s = Scenario::figure_eight(120.0);
        // NED z is down, so climbing means z decreases.
        assert!(s.position(100.0).z < s.position(0.0).z);
        assert_relative_eq!(s.velocity(50.0).z, -0.5, epsilon = 1e-12);
    }

    #[test]
    fn figure_eight_banks_into_the_turn() {
        let s = Scenario::figure_eight(120.0);
        // A quarter of the way through the first lobe the pattern is turning,
        // so the bank angle should be clearly non-zero.
        let (roll, _, _) = to_euler(&s.attitude(30.0));
        assert!(roll.abs() > 1.0_f64.to_radians());
        assert!(roll.abs() < 60.0_f64.to_radians());
    }

    #[test]
    fn figure_eight_returns_to_the_origin_after_one_period() {
        let s = Scenario::figure_eight(240.0);
        let p0 = s.position(0.0);
        let p1 = s.position(120.0);
        assert_relative_eq!(p0.x, p1.x, epsilon = 1e-9);
        assert_relative_eq!(p0.y, p1.y, epsilon = 1e-9);
    }

    /// The specific force has to be consistent with the attitude and the
    /// analytic acceleration: rotating it back into NED and adding gravity must
    /// reproduce `acceleration`.
    #[test]
    fn specific_force_round_trips_to_acceleration() {
        let s = Scenario::figure_eight(120.0);
        for i in 0..40 {
            let t = i as f64 * 3.0;
            let recovered = s.attitude(t) * s.specific_force(t) + gravity_ned();
            assert_relative_eq!(recovered, s.acceleration(t), epsilon = 1e-9);
        }
    }

    #[test]
    fn outage_window_is_respected() {
        let s = Scenario::figure_eight(300.0).with_outage(100.0, 150.0);
        assert!(s.gnss_available(99.0));
        assert!(!s.gnss_available(120.0));
        assert!(s.gnss_available(151.0));
    }

    #[test]
    fn no_outage_by_default() {
        let s = Scenario::figure_eight(300.0);
        assert!(s.gnss_available(0.0));
        assert!(s.gnss_available(299.0));
    }
}
