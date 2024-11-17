//! Error metrics and filter consistency.
//!
//! RMSE answers "how close is the estimate". It does not answer "does the filter
//! know how close it is", which is the question that actually matters when a
//! downstream consumer is going to trust the covariance. The NEES here covers
//! the second question:
//!
//! ```text
//! NEES = e' P^-1 e,     e = truth boxminus estimate
//! ```
//!
//! For a consistent filter the NEES averages to the state dimension. Much above
//! that and the filter is overconfident -- reporting a tighter covariance than
//! its errors justify, which is the dangerous direction. Much below and it is
//! merely pessimistic.

use nalgebra::{Matrix3, Vector3};

use crate::eskf::{boxminus, Eskf, STATE_DIM};
use crate::types::NavState;

/// Standard normal quantile at 97.5%, for the two-sided 95% band.
const Z_975: f64 = 1.959_963_985_f64;

/// The five 3-element blocks of the error state, in order, with their offsets.
///
/// Reporting NEES per block rather than only over the whole 15-element state is
/// what makes an inconsistency actionable: a single number tells you the filter
/// is wrong somewhere, these tell you where.
pub const BLOCKS: [(&str, usize); 5] = [
    ("pos", 0),
    ("vel", 3),
    ("att", 6),
    ("accel_bias", 9),
    ("gyro_bias", 12),
];

/// Running error statistics over a single run.
#[derive(Debug, Clone, Default)]
pub struct ErrorStats {
    n: usize,
    pos_sq: Vector3<f64>,
    vel_sq: Vector3<f64>,
    att_sq: Vector3<f64>,
    nees_sum: f64,
    block_nees_sum: [f64; 5],
    nees_n: usize,
}

impl ErrorStats {
    pub fn new() -> Self {
        Self::default()
    }

    /// Accumulate one epoch.
    ///
    /// Epochs where the covariance is not factorisable are counted for RMSE but
    /// skipped for NEES rather than silently contributing a garbage value.
    pub fn push(&mut self, filter: &Eskf, truth: &NavState) {
        let e = boxminus(truth, filter.state());
        self.n += 1;
        for i in 0..3 {
            self.pos_sq[i] += e[i] * e[i];
            self.vel_sq[i] += e[3 + i] * e[3 + i];
            self.att_sq[i] += e[6 + i] * e[6 + i];
        }
        // Only accumulate when every statistic is available, so the full-state
        // and per-block means are always over the same set of epochs. This runs
        // once per epoch for every Monte Carlo run, so it stays allocation-free.
        let mut blocks = [0.0f64; 5];
        for (slot, (_, offset)) in blocks.iter_mut().zip(BLOCKS.iter()) {
            match block_nees(filter, truth, *offset) {
                Some(v) => *slot = v,
                None => return,
            }
        }
        if let Some(full) = nees(filter, truth) {
            self.nees_sum += full;
            for (acc, v) in self.block_nees_sum.iter_mut().zip(blocks) {
                *acc += v;
            }
            self.nees_n += 1;
        }
    }

    /// Number of epochs accumulated.
    pub fn samples(&self) -> usize {
        self.n
    }

    /// Per-axis position RMSE, metres.
    pub fn pos_rmse(&self) -> Vector3<f64> {
        self.rms(&self.pos_sq)
    }

    /// Per-axis velocity RMSE, m/s.
    pub fn vel_rmse(&self) -> Vector3<f64> {
        self.rms(&self.vel_sq)
    }

    /// Per-axis attitude RMSE about the body axes, degrees.
    pub fn att_rmse_deg(&self) -> Vector3<f64> {
        self.rms(&self.att_sq).map(|x| x.to_degrees())
    }

    /// Horizontal position RMSE, metres -- north and east combined.
    pub fn horizontal_pos_rmse(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        ((self.pos_sq.x + self.pos_sq.y) / self.n as f64).sqrt()
    }

    /// Vertical position RMSE, metres.
    pub fn vertical_pos_rmse(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        (self.pos_sq.z / self.n as f64).sqrt()
    }

    /// Mean NEES over the full 15-element error state. Compare against 15.
    pub fn mean_nees(&self) -> f64 {
        if self.nees_n == 0 {
            return f64::NAN;
        }
        self.nees_sum / self.nees_n as f64
    }

    /// Mean NEES over the position block only. Compare against 3.
    pub fn mean_position_nees(&self) -> f64 {
        self.mean_block_nees()[0]
    }

    /// Mean NEES for each block of [`BLOCKS`], in order. Each compares against 3.
    pub fn mean_block_nees(&self) -> [f64; 5] {
        if self.nees_n == 0 {
            return [f64::NAN; 5];
        }
        self.block_nees_sum.map(|s| s / self.nees_n as f64)
    }

    fn rms(&self, sq: &Vector3<f64>) -> Vector3<f64> {
        if self.n == 0 {
            return Vector3::zeros();
        }
        sq.map(|x| (x / self.n as f64).sqrt())
    }
}

/// NEES over the whole error state. `None` if `P` is not positive definite.
pub fn nees(filter: &Eskf, truth: &NavState) -> Option<f64> {
    let e = boxminus(truth, filter.state());
    let solved = filter.covariance().clone_owned().cholesky()?.solve(&e);
    Some(e.dot(&solved))
}

/// NEES over the position block only, which is the part a user actually feels.
pub fn position_nees(filter: &Eskf, truth: &NavState) -> Option<f64> {
    block_nees(filter, truth, 0)
}

/// NEES over one 3-element block of the error state, using that block's
/// marginal covariance.
///
/// `offset` is the block's first index -- see [`BLOCKS`].
pub fn block_nees(filter: &Eskf, truth: &NavState, offset: usize) -> Option<f64> {
    let e_full = boxminus(truth, filter.state());
    let e = Vector3::new(e_full[offset], e_full[offset + 1], e_full[offset + 2]);
    let p: Matrix3<f64> = filter
        .covariance()
        .fixed_view::<3, 3>(offset, offset)
        .into_owned();
    let solved = p.cholesky()?.solve(&e);
    Some(e.dot(&solved))
}

/// Two-sided 95% acceptance band for an average NEES over `runs` independent
/// samples of a `dof`-dimensional error.
///
/// Uses the Wilson-Hilferty transform for the chi-square quantiles rather than
/// pulling in a statistics crate. It is a cube-root normal approximation, good
/// to well under a percent once the total degrees of freedom exceed ten, which
/// any usable Monte Carlo run does by orders of magnitude.
pub fn anees_bounds(dof: usize, runs: usize) -> (f64, f64) {
    let k = (dof * runs) as f64;
    let lo = chi2_quantile_wh(k, -Z_975) / runs as f64;
    let hi = chi2_quantile_wh(k, Z_975) / runs as f64;
    (lo, hi)
}

/// Wilson-Hilferty chi-square quantile: `k (1 - 2/(9k) + z sqrt(2/(9k)))^3`.
fn chi2_quantile_wh(k: f64, z: f64) -> f64 {
    let a = 2.0 / (9.0 * k);
    let inner = 1.0 - a + z * a.sqrt();
    k * inner.powi(3)
}

/// Convenience: the expected NEES for a consistent filter, i.e. [`STATE_DIM`].
pub fn expected_nees() -> f64 {
    STATE_DIM as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eskf::{FilterConfig, ImuNoise};
    use crate::sim::{Scenario, SensorNoise, SensorSim};
    use approx::assert_relative_eq;

    fn fresh_filter() -> Eskf {
        Eskf::new(
            NavState::identity(),
            FilterConfig::default(),
            ImuNoise::default(),
        )
    }

    #[test]
    fn zero_error_gives_zero_nees() {
        let f = fresh_filter();
        let truth = *f.state();
        assert_relative_eq!(nees(&f, &truth).unwrap(), 0.0, epsilon = 1e-18);
        assert_relative_eq!(position_nees(&f, &truth).unwrap(), 0.0, epsilon = 1e-18);
    }

    /// A one-sigma error on a single axis should contribute exactly 1 to the
    /// NEES, because the initial covariance is diagonal.
    #[test]
    fn one_sigma_error_contributes_one() {
        let f = fresh_filter();
        let cfg = FilterConfig::default();
        let mut truth = *f.state();
        truth.pos.x += cfg.init_pos_sigma.x;
        assert_relative_eq!(position_nees(&f, &truth).unwrap(), 1.0, epsilon = 1e-9);
        assert_relative_eq!(nees(&f, &truth).unwrap(), 1.0, epsilon = 1e-9);
    }

    #[test]
    fn three_sigma_error_contributes_nine() {
        let f = fresh_filter();
        let cfg = FilterConfig::default();
        let mut truth = *f.state();
        truth.pos.y += 3.0 * cfg.init_pos_sigma.y;
        assert_relative_eq!(position_nees(&f, &truth).unwrap(), 9.0, epsilon = 1e-9);
    }

    #[test]
    fn rmse_of_a_constant_error_is_that_error() {
        let f = fresh_filter();
        let mut truth = *f.state();
        truth.pos = Vector3::new(3.0, -4.0, 0.0);
        let mut stats = ErrorStats::new();
        for _ in 0..50 {
            stats.push(&f, &truth);
        }
        assert_eq!(stats.samples(), 50);
        assert_relative_eq!(stats.pos_rmse().x, 3.0, epsilon = 1e-9);
        assert_relative_eq!(stats.pos_rmse().y, 4.0, epsilon = 1e-9);
        assert_relative_eq!(stats.horizontal_pos_rmse(), 5.0, epsilon = 1e-9);
        assert_relative_eq!(stats.vertical_pos_rmse(), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn empty_stats_do_not_divide_by_zero() {
        let stats = ErrorStats::new();
        assert_eq!(stats.samples(), 0);
        assert_relative_eq!(stats.pos_rmse(), Vector3::zeros());
        assert_relative_eq!(stats.horizontal_pos_rmse(), 0.0);
        assert!(stats.mean_nees().is_nan());
    }

    #[test]
    fn attitude_rmse_is_reported_in_degrees() {
        let f = fresh_filter();
        let mut truth = *f.state();
        truth.att = crate::attitude::from_euler(0.0, 0.0, 2.0_f64.to_radians());
        let mut stats = ErrorStats::new();
        stats.push(&f, &truth);
        assert_relative_eq!(stats.att_rmse_deg().z, 2.0, epsilon = 1e-6);
    }

    /// The Wilson-Hilferty band has to bracket the mean and tighten as the run
    /// count grows -- that is the whole point of using it.
    #[test]
    fn anees_bounds_bracket_the_expected_value() {
        for runs in [10, 100, 1000] {
            let (lo, hi) = anees_bounds(STATE_DIM, runs);
            assert!(lo < STATE_DIM as f64, "lower bound {lo} not below 15");
            assert!(hi > STATE_DIM as f64, "upper bound {hi} not above 15");
        }
        let (lo10, hi10) = anees_bounds(STATE_DIM, 10);
        let (lo1000, hi1000) = anees_bounds(STATE_DIM, 1000);
        assert!(hi1000 - lo1000 < hi10 - lo10);
    }

    #[test]
    fn wilson_hilferty_is_close_to_known_quantiles() {
        // chi2 0.975 quantile at 10 dof is 20.483; at 100 dof it is 129.561.
        assert_relative_eq!(chi2_quantile_wh(10.0, Z_975), 20.483, max_relative = 5e-3);
        assert_relative_eq!(chi2_quantile_wh(100.0, Z_975), 129.561, max_relative = 2e-3);
    }

    /// End-to-end smoke check that the metrics plumbing works against a real
    /// short run and produces finite numbers.
    #[test]
    fn stats_over_a_short_run_are_finite() {
        let scenario = Scenario::figure_eight(20.0);
        let cfg = FilterConfig::default();
        let mut sim = SensorSim::new(&scenario, SensorNoise::default(), 12);
        let init = sim.sample_initial_state(&cfg);
        let mut filter = Eskf::new(init, cfg, ImuNoise::default());
        let noise = SensorNoise::default();
        let mut stats = ErrorStats::new();
        for step in sim.run() {
            filter.propagate(&step.imu, step.dt);
            if let Some(fix) = step.gnss {
                filter.update_gnss(&fix, &noise.gnss);
            }
            stats.push(&filter, &step.truth_state());
        }
        assert!(stats.samples() > 0);
        assert!(stats.horizontal_pos_rmse().is_finite());
        assert!(stats.mean_nees().is_finite());
    }
}
