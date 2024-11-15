//! A 15-state error-state Kalman filter for loosely-coupled GNSS/INS fusion.
//!
//! # Why an *error*-state filter
//!
//! The obvious thing to do is to stuff the whole navigation state into a vector
//! and run a textbook EKF over it. That breaks on the attitude: a unit
//! quaternion has four components but only three degrees of freedom, so a
//! covariance defined over it is singular by construction, and renormalising
//! after every update quietly fights the filter.
//!
//! The error-state formulation splits the problem in two:
//!
//! * the **nominal** state ([`NavState`]) holds the full quaternion and is
//!   propagated by the strapdown integrator with no linearisation at all;
//! * the **error** state is a 15-element vector that the Kalman filter actually
//!   estimates, using a 3-element rotation vector for attitude:
//!
//! ```text
//! dx = [ dp(3)  dv(3)  dtheta(3)  db_a(3)  db_g(3) ]
//! ```
//!
//! The two are tied together by a retraction, written here as `boxplus`:
//!
//! ```text
//! p = p_hat + dp,   v = v_hat + dv,   q = q_hat * exp(dtheta),
//! b_a = b_a_hat + db_a,   b_g = b_g_hat + db_g
//! ```
//!
//! Note that `exp(dtheta)` is applied on the *right*, which makes `dtheta` a
//! **body-frame** (local) error. That choice propagates into every Jacobian
//! below, so it must not be mixed with the navigation-frame convention some
//! references use.
//!
//! The error state is zero immediately after every update, so the filter is
//! always linearising about the point it is most accurate at. Full derivation,
//! including the reset step, is in `docs/derivation.md`; the notation follows
//! Sola, "Quaternion kinematics for the error-state Kalman filter" (2017).
//!
//! # What is neglected
//!
//! Earth rotation and transport rate are both dropped. The simulated
//! trajectories are a few kilometres over a few minutes, where those terms are
//! well under the noise floor, but this is emphatically not a filter for a
//! long-haul or high-latitude application.

use nalgebra::{Matrix3, Matrix6, SMatrix, SVector, Vector3, Vector6};

use crate::attitude::{attitude_error, exp_so3, skew};
use crate::strapdown;
use crate::types::{GnssFix, ImuSample, NavState};

/// Size of the error state.
pub const STATE_DIM: usize = 15;

/// Square matrix over the error state.
pub type Matrix15 = SMatrix<f64, STATE_DIM, STATE_DIM>;
/// Column vector over the error state.
pub type Vector15 = SVector<f64, STATE_DIM>;

/// Observation matrix for a position + velocity fix.
type MatrixH = SMatrix<f64, 6, STATE_DIM>;

// Offsets of each block within the error state.
const IDX_POS: usize = 0;
const IDX_VEL: usize = 3;
const IDX_ATT: usize = 6;
const IDX_BA: usize = 9;
const IDX_BG: usize = 12;

/// IMU stochastic error model.
///
/// The two `*_noise_density` terms are continuous-time white noise on the
/// measurements themselves; the two `*_bias_rw` terms drive a random walk on the
/// bias states. Densities are per root-hertz, which is how IMU datasheets quote
/// them, so numbers can be lifted straight off a spec sheet.
#[derive(Debug, Clone, Copy)]
pub struct ImuNoise {
    /// Accelerometer white noise, m/s^2/sqrt(Hz).
    pub accel_noise_density: f64,
    /// Gyroscope white noise, rad/s/sqrt(Hz).
    pub gyro_noise_density: f64,
    /// Accelerometer bias random walk, m/s^2/s/sqrt(Hz).
    pub accel_bias_rw: f64,
    /// Gyroscope bias random walk, rad/s/s/sqrt(Hz).
    pub gyro_bias_rw: f64,
}

impl Default for ImuNoise {
    /// Roughly an industrial-grade MEMS unit -- the class of part you would
    /// actually pair with GNSS on a small vehicle.
    fn default() -> Self {
        Self {
            accel_noise_density: 1.2e-3,
            gyro_noise_density: 2.0e-4,
            accel_bias_rw: 3.0e-5,
            gyro_bias_rw: 4.0e-7,
        }
    }
}

/// GNSS measurement noise, as one-sigma values per axis in NED.
#[derive(Debug, Clone, Copy)]
pub struct GnssNoise {
    /// Position sigma, metres.
    pub pos_sigma: Vector3<f64>,
    /// Velocity sigma, m/s.
    pub vel_sigma: Vector3<f64>,
}

impl Default for GnssNoise {
    fn default() -> Self {
        Self {
            // Vertical is always the weak axis: the satellite geometry is
            // one-sided.
            pos_sigma: Vector3::new(1.5, 1.5, 3.0),
            vel_sigma: Vector3::new(0.05, 0.05, 0.08),
        }
    }
}

impl GnssNoise {
    /// Measurement covariance `R`.
    pub fn covariance(&self) -> Matrix6<f64> {
        let d = Vector6::new(
            self.pos_sigma.x.powi(2),
            self.pos_sigma.y.powi(2),
            self.pos_sigma.z.powi(2),
            self.vel_sigma.x.powi(2),
            self.vel_sigma.y.powi(2),
            self.vel_sigma.z.powi(2),
        );
        Matrix6::from_diagonal(&d)
    }
}

/// Initial uncertainty and gating configuration.
#[derive(Debug, Clone, Copy)]
pub struct FilterConfig {
    /// Initial position sigma, metres, NED.
    pub init_pos_sigma: Vector3<f64>,
    /// Initial velocity sigma, m/s, NED.
    pub init_vel_sigma: Vector3<f64>,
    /// Initial attitude sigma, radians, about the body axes.
    pub init_att_sigma: Vector3<f64>,
    /// Initial accelerometer bias sigma, m/s^2.
    pub init_accel_bias_sigma: Vector3<f64>,
    /// Initial gyroscope bias sigma, rad/s.
    pub init_gyro_bias_sigma: Vector3<f64>,
    /// Chi-square gate on the 6-DOF GNSS innovation. `None` accepts every fix.
    pub gnss_gate_chi2: Option<f64>,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            init_pos_sigma: Vector3::new(5.0, 5.0, 8.0),
            init_vel_sigma: Vector3::new(0.5, 0.5, 0.5),
            // Roll and pitch are observable from the gravity vector almost
            // immediately, so they start tight. Heading is not observable at
            // rest and has to be brought in by manoeuvring, hence the much
            // looser initial sigma on the z axis.
            init_att_sigma: Vector3::new(
                1.0_f64.to_radians(),
                1.0_f64.to_radians(),
                15.0_f64.to_radians(),
            ),
            init_accel_bias_sigma: Vector3::repeat(0.05),
            init_gyro_bias_sigma: Vector3::repeat(2.0e-3),
            // 99.9th percentile of chi-square with 6 degrees of freedom.
            gnss_gate_chi2: Some(22.458),
        }
    }
}

/// Outcome of a single GNSS update, returned so callers can log it.
#[derive(Debug, Clone, Copy)]
pub struct GnssUpdate {
    /// Measurement time.
    pub t: f64,
    /// Innovation `z - h(x)`: position residual then velocity residual.
    pub residual: Vector6<f64>,
    /// Normalised innovation squared, `y' S^-1 y`.
    pub nis: f64,
    /// False when the chi-square gate rejected the fix.
    pub accepted: bool,
}

/// Apply an error-state increment to a nominal state.
///
/// This is the retraction described in the module docs. The attitude increment
/// is applied with the exact exponential map rather than the small-angle
/// approximation; it costs one `sin`/`cos` and removes any need to renormalise.
pub fn boxplus(state: &NavState, dx: &Vector15) -> NavState {
    let dtheta = dx.fixed_rows::<3>(IDX_ATT).into_owned();
    NavState {
        pos: state.pos + dx.fixed_rows::<3>(IDX_POS),
        vel: state.vel + dx.fixed_rows::<3>(IDX_VEL),
        att: state.att * exp_so3(&dtheta),
        accel_bias: state.accel_bias + dx.fixed_rows::<3>(IDX_BA),
        gyro_bias: state.gyro_bias + dx.fixed_rows::<3>(IDX_BG),
    }
}

/// Inverse of [`boxplus`]: the increment `dx` for which `boxplus(b, dx) == a`.
pub fn boxminus(a: &NavState, b: &NavState) -> Vector15 {
    let mut dx = Vector15::zeros();
    dx.fixed_rows_mut::<3>(IDX_POS).copy_from(&(a.pos - b.pos));
    dx.fixed_rows_mut::<3>(IDX_VEL).copy_from(&(a.vel - b.vel));
    dx.fixed_rows_mut::<3>(IDX_ATT)
        .copy_from(&attitude_error(&b.att, &a.att));
    dx.fixed_rows_mut::<3>(IDX_BA)
        .copy_from(&(a.accel_bias - b.accel_bias));
    dx.fixed_rows_mut::<3>(IDX_BG)
        .copy_from(&(a.gyro_bias - b.gyro_bias));
    dx
}

/// The filter.
#[derive(Debug, Clone)]
pub struct Eskf {
    nominal: NavState,
    p: Matrix15,
    imu_noise: ImuNoise,
    config: FilterConfig,
    t: f64,
}

impl Eskf {
    /// Start the filter from a nominal state and the configured initial
    /// uncertainty.
    pub fn new(initial: NavState, config: FilterConfig, imu_noise: ImuNoise) -> Self {
        let mut diag = Vector15::zeros();
        for i in 0..3 {
            diag[IDX_POS + i] = config.init_pos_sigma[i].powi(2);
            diag[IDX_VEL + i] = config.init_vel_sigma[i].powi(2);
            diag[IDX_ATT + i] = config.init_att_sigma[i].powi(2);
            diag[IDX_BA + i] = config.init_accel_bias_sigma[i].powi(2);
            diag[IDX_BG + i] = config.init_gyro_bias_sigma[i].powi(2);
        }
        Self {
            nominal: initial,
            p: Matrix15::from_diagonal(&diag),
            imu_noise,
            config,
            t: 0.0,
        }
    }

    /// The current nominal state estimate.
    pub fn state(&self) -> &NavState {
        &self.nominal
    }

    /// The current error-state covariance.
    pub fn covariance(&self) -> &Matrix15 {
        &self.p
    }

    /// Time of the most recently processed measurement.
    pub fn time(&self) -> f64 {
        self.t
    }

    /// One-sigma position uncertainty per NED axis, metres.
    pub fn pos_sigma(&self) -> Vector3<f64> {
        Vector3::new(
            self.p[(IDX_POS, IDX_POS)].max(0.0).sqrt(),
            self.p[(IDX_POS + 1, IDX_POS + 1)].max(0.0).sqrt(),
            self.p[(IDX_POS + 2, IDX_POS + 2)].max(0.0).sqrt(),
        )
    }

    /// One-sigma velocity uncertainty per NED axis, m/s.
    pub fn vel_sigma(&self) -> Vector3<f64> {
        Vector3::new(
            self.p[(IDX_VEL, IDX_VEL)].max(0.0).sqrt(),
            self.p[(IDX_VEL + 1, IDX_VEL + 1)].max(0.0).sqrt(),
            self.p[(IDX_VEL + 2, IDX_VEL + 2)].max(0.0).sqrt(),
        )
    }

    /// One-sigma attitude uncertainty about each body axis, radians.
    pub fn att_sigma(&self) -> Vector3<f64> {
        Vector3::new(
            self.p[(IDX_ATT, IDX_ATT)].max(0.0).sqrt(),
            self.p[(IDX_ATT + 1, IDX_ATT + 1)].max(0.0).sqrt(),
            self.p[(IDX_ATT + 2, IDX_ATT + 2)].max(0.0).sqrt(),
        )
    }

    /// Continuous-time error-state Jacobian `F`, evaluated at the current
    /// nominal state with bias-corrected IMU inputs.
    ///
    /// Non-zero blocks, with `R = R(q_hat)`:
    ///
    /// ```text
    /// d(dp)/d(dv)      =  I
    /// d(dv)/d(dtheta)  = -R [a]_x        a = accel - b_a
    /// d(dv)/d(db_a)    = -R
    /// d(dtheta)/d(dtheta) = -[w]_x       w = gyro  - b_g
    /// d(dtheta)/d(db_g)   = -I
    /// ```
    ///
    /// The bias rows are all zero: biases are modelled as random walks, so they
    /// have no deterministic dynamics, only process noise.
    fn continuous_jacobian(&self, accel_b: &Vector3<f64>, omega_b: &Vector3<f64>) -> Matrix15 {
        let r = self.nominal.att.to_rotation_matrix().into_inner();
        let mut f = Matrix15::zeros();

        f.fixed_view_mut::<3, 3>(IDX_POS, IDX_VEL)
            .copy_from(&Matrix3::identity());
        f.fixed_view_mut::<3, 3>(IDX_VEL, IDX_ATT)
            .copy_from(&(-r * skew(accel_b)));
        f.fixed_view_mut::<3, 3>(IDX_VEL, IDX_BA).copy_from(&(-r));
        f.fixed_view_mut::<3, 3>(IDX_ATT, IDX_ATT)
            .copy_from(&(-skew(omega_b)));
        f.fixed_view_mut::<3, 3>(IDX_ATT, IDX_BG)
            .copy_from(&(-Matrix3::identity()));

        f
    }

    /// Discrete transition matrix, second-order truncation of `exp(F dt)`.
    ///
    /// First order is the usual choice and is perfectly serviceable at 200 Hz,
    /// but the second-order term is one 15x15 product and it is what lets the
    /// numerical-Jacobian test in this module hold to 1e-6 instead of 1e-3.
    /// Cheap insurance against a sign error going unnoticed.
    fn transition_matrix(
        &self,
        accel_b: &Vector3<f64>,
        omega_b: &Vector3<f64>,
        dt: f64,
    ) -> Matrix15 {
        let fdt = self.continuous_jacobian(accel_b, omega_b) * dt;
        Matrix15::identity() + fdt + 0.5 * (fdt * fdt)
    }

    /// Discrete process noise.
    ///
    /// Accelerometer white noise drives velocity, and therefore position
    /// through the double integral -- hence the `dt^3/3` and `dt^2/2` terms in
    /// the position/velocity block, which are the exact integrals for a
    /// constant-acceleration noise input. Because the accelerometer noise is
    /// isotropic, rotating it into the navigation frame leaves it unchanged
    /// (`R sigma^2 I R' = sigma^2 I`), so no rotation appears here.
    ///
    /// The attitude/gyro-bias cross-covariance is neglected; over a 5 ms step
    /// it is several orders of magnitude below the diagonal.
    fn process_noise(&self, dt: f64) -> Matrix15 {
        let va = self.imu_noise.accel_noise_density.powi(2);
        let vg = self.imu_noise.gyro_noise_density.powi(2);
        let vba = self.imu_noise.accel_bias_rw.powi(2);
        let vbg = self.imu_noise.gyro_bias_rw.powi(2);

        let mut q = Matrix15::zeros();
        let i3 = Matrix3::identity();

        q.fixed_view_mut::<3, 3>(IDX_POS, IDX_POS)
            .copy_from(&(i3 * (va * dt.powi(3) / 3.0)));
        q.fixed_view_mut::<3, 3>(IDX_POS, IDX_VEL)
            .copy_from(&(i3 * (va * dt.powi(2) / 2.0)));
        q.fixed_view_mut::<3, 3>(IDX_VEL, IDX_POS)
            .copy_from(&(i3 * (va * dt.powi(2) / 2.0)));
        q.fixed_view_mut::<3, 3>(IDX_VEL, IDX_VEL)
            .copy_from(&(i3 * (va * dt)));
        q.fixed_view_mut::<3, 3>(IDX_ATT, IDX_ATT)
            .copy_from(&(i3 * (vg * dt)));
        q.fixed_view_mut::<3, 3>(IDX_BA, IDX_BA)
            .copy_from(&(i3 * (vba * dt)));
        q.fixed_view_mut::<3, 3>(IDX_BG, IDX_BG)
            .copy_from(&(i3 * (vbg * dt)));

        q
    }

    /// Propagate nominal state and covariance across one IMU interval.
    ///
    /// The error state itself is not propagated: it is zero going in (the last
    /// update reset it) and the dynamics are linear in it, so it stays zero. All
    /// that moves is the covariance.
    pub fn propagate(&mut self, imu: &ImuSample, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        let accel_b = imu.accel - self.nominal.accel_bias;
        let omega_b = imu.gyro - self.nominal.gyro_bias;

        let phi = self.transition_matrix(&accel_b, &omega_b, dt);
        self.nominal = strapdown::propagate(&self.nominal, imu, dt);
        self.p = phi * self.p * phi.transpose() + self.process_noise(dt);
        self.symmetrize();
        self.t = imu.t;
    }

    /// Fold in a loosely-coupled GNSS position/velocity fix.
    pub fn update_gnss(&mut self, fix: &GnssFix, noise: &GnssNoise) -> GnssUpdate {
        let mut h = MatrixH::zeros();
        h.fixed_view_mut::<3, 3>(0, IDX_POS)
            .copy_from(&Matrix3::identity());
        h.fixed_view_mut::<3, 3>(3, IDX_VEL)
            .copy_from(&Matrix3::identity());

        let mut residual = Vector6::zeros();
        residual
            .fixed_rows_mut::<3>(0)
            .copy_from(&(fix.pos_ned - self.nominal.pos));
        residual
            .fixed_rows_mut::<3>(3)
            .copy_from(&(fix.vel_ned - self.nominal.vel));

        let s = h * self.p * h.transpose() + noise.covariance();
        let Some(s_inv) = s.try_inverse() else {
            // A singular innovation covariance means something upstream has
            // already gone wrong; drop the fix rather than poison the state.
            return GnssUpdate {
                t: fix.t,
                residual,
                nis: f64::INFINITY,
                accepted: false,
            };
        };

        let nis = (residual.transpose() * s_inv * residual)[(0, 0)];
        if let Some(gate) = self.config.gnss_gate_chi2 {
            if nis > gate {
                self.t = fix.t;
                return GnssUpdate {
                    t: fix.t,
                    residual,
                    nis,
                    accepted: false,
                };
            }
        }

        let k = self.p * h.transpose() * s_inv;
        let dx = k * residual;

        self.nominal = boxplus(&self.nominal, &dx);

        // Joseph form. The textbook (I - K H) P is algebraically identical but
        // loses symmetry after a few thousand updates; this form does not.
        let i_kh = Matrix15::identity() - k * h;
        self.p = i_kh * self.p * i_kh.transpose() + k * noise.covariance() * k.transpose();

        self.reset_error_state(&dx.fixed_rows::<3>(IDX_ATT).into_owned());
        self.symmetrize();
        self.t = fix.t;

        GnssUpdate {
            t: fix.t,
            residual,
            nis,
            accepted: true,
        }
    }

    /// Transform the covariance to account for having folded the attitude error
    /// into the nominal quaternion.
    ///
    /// Because the correction moved the linearisation point, the covariance is
    /// no longer expressed about the same local frame. To first order the
    /// change of variables is `G = I - [dtheta/2]_x` on the attitude block and
    /// identity elsewhere. The effect is tiny for small corrections, but it is
    /// the difference between a filter that is consistent and one that is
    /// slightly optimistic, and it shows up in the NEES.
    fn reset_error_state(&mut self, dtheta: &Vector3<f64>) {
        let mut g = Matrix15::identity();
        g.fixed_view_mut::<3, 3>(IDX_ATT, IDX_ATT)
            .copy_from(&(Matrix3::identity() - skew(&(dtheta * 0.5))));
        self.p = g * self.p * g.transpose();
    }

    /// Force exact symmetry. Round-off makes `P` drift by ~1e-18 per step,
    /// which is harmless until a Cholesky somewhere decides it is not.
    fn symmetrize(&mut self) {
        self.p = 0.5 * (self.p + self.p.transpose());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attitude;
    use crate::types::GRAVITY;
    use approx::assert_relative_eq;

    fn test_state() -> NavState {
        NavState {
            pos: Vector3::new(120.0, -45.0, -300.0),
            vel: Vector3::new(60.0, 8.0, -2.0),
            att: attitude::from_euler(0.12, -0.08, 1.1),
            accel_bias: Vector3::new(0.02, -0.01, 0.03),
            gyro_bias: Vector3::new(1e-3, 5e-4, -8e-4),
        }
    }

    fn test_imu() -> ImuSample {
        ImuSample {
            t: 0.0,
            accel: Vector3::new(0.8, 1.4, -GRAVITY + 0.3),
            gyro: Vector3::new(0.05, -0.03, 0.11),
        }
    }

    #[test]
    fn boxplus_boxminus_round_trip() {
        let s = test_state();
        let mut dx = Vector15::zeros();
        for i in 0..STATE_DIM {
            dx[i] = 0.01 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let moved = boxplus(&s, &dx);
        assert_relative_eq!(boxminus(&moved, &s), dx, epsilon = 1e-10);
    }

    #[test]
    fn boxminus_of_identical_states_is_zero() {
        let s = test_state();
        assert_relative_eq!(boxminus(&s, &s), Vector15::zeros(), epsilon = 1e-14);
    }

    /// The important test in this file.
    ///
    /// Perturb the nominal state along each of the 15 error directions, run the
    /// perturbed and unperturbed states through the real nonlinear strapdown
    /// integrator, and difference the results. That gives a numerical transition
    /// matrix which must agree with the analytic one. A sign error or a
    /// transposed block anywhere in `continuous_jacobian` fails this
    /// immediately, which is not true of any end-to-end RMSE check.
    #[test]
    fn analytic_transition_matrix_matches_numerical() {
        let s = test_state();
        let imu = test_imu();
        let dt = 1e-3;
        let eps = 1e-6;

        let filter = Eskf::new(s, FilterConfig::default(), ImuNoise::default());
        let accel_b = imu.accel - s.accel_bias;
        let omega_b = imu.gyro - s.gyro_bias;
        let analytic = filter.transition_matrix(&accel_b, &omega_b, dt);

        let base_next = strapdown::propagate(&s, &imu, dt);

        let mut numerical = Matrix15::zeros();
        for col in 0..STATE_DIM {
            let mut dx = Vector15::zeros();
            dx[col] = eps;
            let perturbed_next = strapdown::propagate(&boxplus(&s, &dx), &imu, dt);
            let d_next = boxminus(&perturbed_next, &base_next) / eps;
            numerical.set_column(col, &d_next);
        }

        assert_relative_eq!(numerical, analytic, epsilon = 1e-6);
    }

    #[test]
    fn initial_covariance_matches_configured_sigmas() {
        let cfg = FilterConfig::default();
        let f = Eskf::new(NavState::identity(), cfg, ImuNoise::default());
        assert_relative_eq!(f.pos_sigma(), cfg.init_pos_sigma, epsilon = 1e-12);
        assert_relative_eq!(f.vel_sigma(), cfg.init_vel_sigma, epsilon = 1e-12);
        assert_relative_eq!(f.att_sigma(), cfg.init_att_sigma, epsilon = 1e-12);
    }

    #[test]
    fn covariance_grows_while_dead_reckoning() {
        let mut f = Eskf::new(
            NavState::identity(),
            FilterConfig::default(),
            ImuNoise::default(),
        );
        let before = f.pos_sigma();
        let imu = ImuSample {
            t: 0.0,
            accel: Vector3::new(0.0, 0.0, -GRAVITY),
            gyro: Vector3::zeros(),
        };
        for i in 0..2000 {
            f.propagate(
                &ImuSample {
                    t: i as f64 * 0.005,
                    ..imu
                },
                0.005,
            );
        }
        assert!(f.pos_sigma().x > before.x);
        assert!(f.att_sigma().z >= f.att_sigma().x);
    }

    #[test]
    fn covariance_stays_symmetric_and_positive_definite() {
        let mut f = Eskf::new(test_state(), FilterConfig::default(), ImuNoise::default());
        let noise = GnssNoise::default();
        for i in 0..600 {
            let t = i as f64 * 0.005;
            f.propagate(&ImuSample { t, ..test_imu() }, 0.005);
            if i % 40 == 0 {
                let s = *f.state();
                f.update_gnss(
                    &GnssFix {
                        t,
                        pos_ned: s.pos + Vector3::new(0.4, -0.3, 0.9),
                        vel_ned: s.vel + Vector3::new(0.02, 0.01, -0.03),
                    },
                    &noise,
                );
            }
        }
        let p = f.covariance();
        assert_relative_eq!(*p, p.transpose(), epsilon = 1e-18);
        assert!(
            p.cholesky().is_some(),
            "covariance lost positive definiteness"
        );
        for i in 0..STATE_DIM {
            assert!(p[(i, i)] > 0.0);
        }
    }

    #[test]
    fn update_reduces_position_uncertainty() {
        let mut f = Eskf::new(
            NavState::identity(),
            FilterConfig::default(),
            ImuNoise::default(),
        );
        let before = f.pos_sigma().x;
        let out = f.update_gnss(
            &GnssFix {
                t: 0.0,
                pos_ned: Vector3::new(0.5, -0.2, 0.1),
                vel_ned: Vector3::zeros(),
            },
            &GnssNoise::default(),
        );
        assert!(out.accepted);
        assert!(f.pos_sigma().x < before);
    }

    #[test]
    fn update_pulls_the_estimate_toward_the_fix() {
        let mut f = Eskf::new(
            NavState::identity(),
            FilterConfig::default(),
            ImuNoise::default(),
        );
        let fix = GnssFix {
            t: 0.0,
            pos_ned: Vector3::new(4.0, 0.0, 0.0),
            vel_ned: Vector3::zeros(),
        };
        f.update_gnss(&fix, &GnssNoise::default());
        // Initial position sigma (5 m) is larger than the GNSS sigma (1.5 m),
        // so the fix should dominate and the estimate should land past halfway.
        assert!(f.state().pos.x > 2.0);
        assert!(f.state().pos.x < 4.0);
    }

    #[test]
    fn chi_square_gate_rejects_a_wild_fix() {
        let mut f = Eskf::new(
            NavState::identity(),
            FilterConfig::default(),
            ImuNoise::default(),
        );
        let before = *f.state();
        let out = f.update_gnss(
            &GnssFix {
                t: 1.0,
                pos_ned: Vector3::new(5000.0, -3000.0, 900.0),
                vel_ned: Vector3::new(200.0, 0.0, 0.0),
            },
            &GnssNoise::default(),
        );
        assert!(!out.accepted);
        assert!(out.nis > 22.458);
        assert_eq!(f.state().pos, before.pos);
    }

    #[test]
    fn gate_can_be_disabled() {
        let cfg = FilterConfig {
            gnss_gate_chi2: None,
            ..Default::default()
        };
        let mut f = Eskf::new(NavState::identity(), cfg, ImuNoise::default());
        let out = f.update_gnss(
            &GnssFix {
                t: 1.0,
                pos_ned: Vector3::new(5000.0, 0.0, 0.0),
                vel_ned: Vector3::zeros(),
            },
            &GnssNoise::default(),
        );
        assert!(out.accepted);
    }

    #[test]
    fn zero_dt_is_a_no_op() {
        let mut f = Eskf::new(test_state(), FilterConfig::default(), ImuNoise::default());
        let before = f.covariance().clone_owned();
        let state_before = *f.state();
        f.propagate(&test_imu(), 0.0);
        assert_eq!(*f.state(), state_before);
        assert_relative_eq!(*f.covariance(), before, epsilon = 1e-18);
    }

    #[test]
    fn residual_is_measurement_minus_prediction() {
        let mut f = Eskf::new(
            NavState::identity(),
            FilterConfig::default(),
            ImuNoise::default(),
        );
        let out = f.update_gnss(
            &GnssFix {
                t: 0.0,
                pos_ned: Vector3::new(1.0, 2.0, 3.0),
                vel_ned: Vector3::new(0.1, 0.2, 0.3),
            },
            &GnssNoise::default(),
        );
        assert_relative_eq!(out.residual[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(out.residual[4], 0.2, epsilon = 1e-12);
    }
}
