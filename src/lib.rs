//! Loosely-coupled GNSS/INS sensor fusion.
//!
//! A 15-state error-state Kalman filter that blends a strapdown inertial
//! solution with GNSS position/velocity fixes, plus enough simulation
//! machinery to test it honestly.
//!
//! # Layout
//!
//! * [`eskf`] -- the filter: error-state definition, Jacobians, GNSS update.
//! * [`strapdown`] -- nominal IMU integration (the dead-reckoning half).
//! * [`attitude`] -- quaternion conventions and SO(3) helpers.
//! * [`sim`] -- analytic truth trajectories and the sensor error models used to
//!   turn them into IMU and GNSS streams.
//! * [`metrics`] -- RMSE and the NEES consistency statistic.
//!
//! # Frames
//!
//! Navigation frame is a local-tangent-plane NED: x north, y east, z **down**,
//! so gravity is `+z`. Body frame is x forward, y right, z down. Every
//! quaternion is `q_nb` (body to navigation). This is stated once here and once
//! in [`attitude`], and nothing in the crate deviates from it.
//!
//! # Example
//!
//! ```no_run
//! use nav_fusion::eskf::{Eskf, FilterConfig, GnssNoise, ImuNoise};
//! use nav_fusion::sim::{Scenario, SensorSim};
//! use nav_fusion::NavState;
//!
//! let scenario = Scenario::figure_eight(120.0);
//! let mut sensors = SensorSim::new(&scenario, Default::default(), 42);
//! let mut filter = Eskf::new(
//!     NavState::identity(),
//!     FilterConfig::default(),
//!     ImuNoise::default(),
//! );
//!
//! let gnss_noise = GnssNoise::default();
//! for step in sensors.run() {
//!     filter.propagate(&step.imu, step.dt);
//!     if let Some(fix) = step.gnss {
//!         filter.update_gnss(&fix, &gnss_noise);
//!     }
//! }
//! println!("final position: {:?}", filter.state().pos);
//! ```

pub mod attitude;
pub mod eskf;
pub mod metrics;
pub mod sim;
pub mod strapdown;
pub mod types;

pub use eskf::{Eskf, FilterConfig, GnssNoise, GnssUpdate, ImuNoise};
pub use types::{gravity_ned, GnssFix, ImuSample, NavState, GRAVITY};
