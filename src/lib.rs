//! Loosely-coupled GNSS/INS sensor fusion.
//!
//! # Frames
//!
//! Navigation frame is a local-tangent-plane NED: x north, y east, z **down**,
//! so gravity is `+z`. Body frame is x forward, y right, z down. Every
//! quaternion is `q_nb` (body to navigation).

pub mod attitude;
