//! Simulation: analytic truth trajectories and the sensor error models that
//! turn them into IMU and GNSS streams.
//!
//! Everything here is seeded and deterministic. A scenario plus a `u64` seed
//! fully determines a run, which is what makes the Monte Carlo consistency
//! numbers in the README reproducible.

pub mod sensors;
pub mod trajectory;

pub use sensors::{SensorNoise, SensorSim, SimStep};
pub use trajectory::{Scenario, TrajectoryKind, TruthSample};
