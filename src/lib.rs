//! Loosely-coupled GNSS/INS sensor fusion.
//!
//! A 15-state error-state Kalman filter that blends a strapdown inertial
//! solution with GNSS position/velocity fixes.
//!
//! # Frames
//!
//! Navigation frame is a local-tangent-plane NED: x north, y east, z **down**,
//! so gravity is `+z`. Body frame is x forward, y right, z down. Every
//! quaternion is `q_nb` (body to navigation).

pub mod attitude;
pub mod eskf;
pub mod sim;
pub mod strapdown;
pub mod types;

pub use eskf::{Eskf, FilterConfig, GnssNoise, GnssUpdate, ImuNoise};
pub use types::{gravity_ned, GnssFix, ImuSample, NavState, GRAVITY};
