//! Turning a truth trajectory into the measurements a real system would see.
//!
//! Three error sources are modelled per inertial channel: a turn-on bias drawn
//! once at start-up, a random walk on that bias, and white noise on the
//! measurement itself. GNSS gets white noise only, which is optimistic --
//! real fixes are time-correlated through the atmosphere and the satellite
//! geometry. The README says so.

use nalgebra::Vector3;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

use crate::attitude::exp_so3;
use crate::eskf::{FilterConfig, GnssNoise, ImuNoise};
use crate::sim::trajectory::{Scenario, TruthSample};
use crate::types::{GnssFix, ImuSample, NavState};

/// The full sensor error model.
#[derive(Debug, Clone, Copy)]
pub struct SensorNoise {
    pub imu: ImuNoise,
    pub gnss: GnssNoise,
    /// One-sigma turn-on accelerometer bias, m/s^2.
    pub initial_accel_bias_sigma: Vector3<f64>,
    /// One-sigma turn-on gyroscope bias, rad/s.
    pub initial_gyro_bias_sigma: Vector3<f64>,
}

impl Default for SensorNoise {
    /// Deliberately matched to [`FilterConfig::default`].
    ///
    /// If the simulator drew turn-on biases from a wider distribution than the
    /// filter's initial covariance describes, the filter would be overconfident
    /// and the NEES would blow up -- and it would look like a filter bug rather
    /// than a mismatched test harness. Keeping the two in sync means a NEES
    /// excursion is real information.
    fn default() -> Self {
        let cfg = FilterConfig::default();
        Self {
            imu: ImuNoise::default(),
            gnss: GnssNoise::default(),
            initial_accel_bias_sigma: cfg.init_accel_bias_sigma,
            initial_gyro_bias_sigma: cfg.init_gyro_bias_sigma,
        }
    }
}

/// One simulated epoch.
#[derive(Debug, Clone, Copy)]
pub struct SimStep {
    /// Time at the end of the interval this step covers.
    pub t: f64,
    /// Length of the interval, seconds.
    pub dt: f64,
    pub imu: ImuSample,
    /// A fix, when one is due and GNSS is not in outage.
    pub gnss: Option<GnssFix>,
    pub truth: TruthSample,
    pub true_accel_bias: Vector3<f64>,
    pub true_gyro_bias: Vector3<f64>,
}

impl SimStep {
    /// Truth packaged as a [`NavState`], including the true biases, so it can be
    /// differenced against the filter estimate directly.
    pub fn truth_state(&self) -> NavState {
        NavState {
            pos: self.truth.pos,
            vel: self.truth.vel,
            att: self.truth.att,
            accel_bias: self.true_accel_bias,
            gyro_bias: self.true_gyro_bias,
        }
    }
}

/// Sensor simulator over a [`Scenario`].
///
/// Seeded from a `u64`, so a run is reproducible: the same seed gives the same
/// noise sequence on any machine.
pub struct SensorSim {
    scenario: Scenario,
    noise: SensorNoise,
    rng: StdRng,
    accel_bias: Vector3<f64>,
    gyro_bias: Vector3<f64>,
}

impl SensorSim {
    /// Build a simulator and draw the turn-on biases.
    pub fn new(scenario: &Scenario, noise: SensorNoise, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let accel_bias = gaussian_vec(&mut rng, &noise.initial_accel_bias_sigma);
        let gyro_bias = gaussian_vec(&mut rng, &noise.initial_gyro_bias_sigma);
        Self {
            scenario: *scenario,
            noise,
            rng,
            accel_bias,
            gyro_bias,
        }
    }

    /// The turn-on biases that were drawn for this run.
    pub fn initial_biases(&self) -> (Vector3<f64>, Vector3<f64>) {
        (self.accel_bias, self.gyro_bias)
    }

    /// Draw a plausible starting estimate: truth perturbed by a sample from the
    /// filter's initial covariance.
    ///
    /// The bias estimates are left at zero rather than being perturbed. The
    /// filter's initial bias covariance already describes the distribution the
    /// *true* bias was drawn from, so starting the estimate at zero makes the
    /// initial error exactly that draw. Perturbing the estimate as well would
    /// double the variance of the initial error and make the filter look
    /// inconsistent for no reason.
    ///
    /// Call this before [`SensorSim::run`] to keep the noise sequence
    /// reproducible.
    pub fn sample_initial_state(&mut self, cfg: &FilterConfig) -> NavState {
        let truth = self.scenario.truth_at(0.0);
        let dpos = gaussian_vec(&mut self.rng, &cfg.init_pos_sigma);
        let dvel = gaussian_vec(&mut self.rng, &cfg.init_vel_sigma);
        let dtheta = gaussian_vec(&mut self.rng, &cfg.init_att_sigma);
        NavState {
            pos: truth.pos + dpos,
            vel: truth.vel + dvel,
            att: truth.att * exp_so3(&dtheta),
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
        }
    }

    /// Walk the whole scenario and produce every epoch.
    ///
    /// Sample `i` covers the interval ending at `t = (i + 1) / imu_rate`, and
    /// the ideal IMU values are evaluated at the *midpoint* of that interval.
    /// Mid-interval sampling is what the second-order strapdown integrator
    /// assumes; using the value at either endpoint instead leaves a systematic
    /// half-step error that looks exactly like a small bias.
    pub fn run(&mut self) -> Vec<SimStep> {
        let dt = 1.0 / self.scenario.imu_rate;
        let n = (self.scenario.duration * self.scenario.imu_rate).round() as usize;
        let decim = (self.scenario.imu_rate / self.scenario.gnss_rate)
            .round()
            .max(1.0) as usize;

        let accel_sigma = self.noise.imu.accel_noise_density / dt.sqrt();
        let gyro_sigma = self.noise.imu.gyro_noise_density / dt.sqrt();
        let accel_rw_sigma = self.noise.imu.accel_bias_rw * dt.sqrt();
        let gyro_rw_sigma = self.noise.imu.gyro_bias_rw * dt.sqrt();

        let mut steps = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i + 1) as f64 * dt;
            let ideal = self.scenario.truth_at(t - 0.5 * dt);

            let accel = ideal.accel_b
                + self.accel_bias
                + gaussian_vec(&mut self.rng, &Vector3::repeat(accel_sigma));
            let gyro = ideal.gyro_b
                + self.gyro_bias
                + gaussian_vec(&mut self.rng, &Vector3::repeat(gyro_sigma));

            let true_accel_bias = self.accel_bias;
            let true_gyro_bias = self.gyro_bias;

            // Advance the random walk after using the current value, so the
            // reported bias is the one that actually corrupted the sample.
            self.accel_bias += gaussian_vec(&mut self.rng, &Vector3::repeat(accel_rw_sigma));
            self.gyro_bias += gaussian_vec(&mut self.rng, &Vector3::repeat(gyro_rw_sigma));

            let truth = self.scenario.truth_at(t);
            let gnss = if (i + 1) % decim == 0 && self.scenario.gnss_available(t) {
                Some(GnssFix {
                    t,
                    pos_ned: truth.pos + gaussian_vec(&mut self.rng, &self.noise.gnss.pos_sigma),
                    vel_ned: truth.vel + gaussian_vec(&mut self.rng, &self.noise.gnss.vel_sigma),
                })
            } else {
                None
            };

            steps.push(SimStep {
                t,
                dt,
                imu: ImuSample { t, accel, gyro },
                gnss,
                truth,
                true_accel_bias,
                true_gyro_bias,
            });
        }
        steps
    }
}

/// Zero-mean Gaussian vector with per-axis sigma. A zero sigma yields exactly
/// zero rather than tripping `Normal::new`, which rejects a zero standard
/// deviation.
fn gaussian_vec(rng: &mut StdRng, sigma: &Vector3<f64>) -> Vector3<f64> {
    let mut out = Vector3::zeros();
    for i in 0..3 {
        if sigma[i] > 0.0 {
            let dist = Normal::new(0.0, sigma[i]).expect("sigma is finite and positive");
            out[i] = dist.sample(rng);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::GRAVITY;
    use approx::assert_relative_eq;

    fn noiseless() -> SensorNoise {
        SensorNoise {
            imu: ImuNoise {
                accel_noise_density: 0.0,
                gyro_noise_density: 0.0,
                accel_bias_rw: 0.0,
                gyro_bias_rw: 0.0,
            },
            gnss: GnssNoise {
                pos_sigma: Vector3::zeros(),
                vel_sigma: Vector3::zeros(),
            },
            initial_accel_bias_sigma: Vector3::zeros(),
            initial_gyro_bias_sigma: Vector3::zeros(),
        }
    }

    #[test]
    fn noiseless_static_run_reads_exactly_minus_g() {
        let s = Scenario::static_hold(1.0);
        let mut sim = SensorSim::new(&s, noiseless(), 1);
        for step in sim.run() {
            assert_relative_eq!(
                step.imu.accel,
                Vector3::new(0.0, 0.0, -GRAVITY),
                epsilon = 1e-12
            );
            assert_relative_eq!(step.imu.gyro, Vector3::zeros(), epsilon = 1e-9);
        }
    }

    #[test]
    fn noiseless_gnss_is_exactly_truth() {
        let s = Scenario::figure_eight(20.0);
        let mut sim = SensorSim::new(&s, noiseless(), 2);
        let mut fixes = 0;
        for step in sim.run() {
            if let Some(fix) = step.gnss {
                assert_relative_eq!(fix.pos_ned, step.truth.pos, epsilon = 1e-12);
                assert_relative_eq!(fix.vel_ned, step.truth.vel, epsilon = 1e-12);
                fixes += 1;
            }
        }
        assert_eq!(fixes, 100, "20 s at 5 Hz");
    }

    #[test]
    fn sample_count_and_rate_are_consistent() {
        let s = Scenario::figure_eight(10.0);
        let mut sim = SensorSim::new(&s, SensorNoise::default(), 3);
        let steps = sim.run();
        assert_eq!(steps.len(), 2000);
        assert_relative_eq!(steps[0].dt, 0.005, epsilon = 1e-15);
        assert_relative_eq!(steps[0].t, 0.005, epsilon = 1e-15);
        assert_relative_eq!(steps.last().unwrap().t, 10.0, epsilon = 1e-12);
    }

    #[test]
    fn outage_suppresses_fixes() {
        let s = Scenario::figure_eight(30.0).with_outage(10.0, 20.0);
        let mut sim = SensorSim::new(&s, SensorNoise::default(), 4);
        for step in sim.run() {
            if step.t >= 10.0 && step.t <= 20.0 {
                assert!(
                    step.gnss.is_none(),
                    "fix leaked into the outage at {}",
                    step.t
                );
            }
        }
    }

    #[test]
    fn same_seed_gives_identical_runs() {
        let s = Scenario::figure_eight(5.0);
        let a = SensorSim::new(&s, SensorNoise::default(), 99).run();
        let b = SensorSim::new(&s, SensorNoise::default(), 99).run();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.imu.accel, y.imu.accel);
            assert_eq!(x.imu.gyro, y.imu.gyro);
        }
    }

    #[test]
    fn different_seeds_give_different_runs() {
        let s = Scenario::figure_eight(5.0);
        let a = SensorSim::new(&s, SensorNoise::default(), 1).run();
        let b = SensorSim::new(&s, SensorNoise::default(), 2).run();
        assert!(a
            .iter()
            .zip(b.iter())
            .any(|(x, y)| x.imu.accel != y.imu.accel));
    }

    #[test]
    fn turn_on_bias_is_drawn_and_reported() {
        let s = Scenario::static_hold(1.0);
        let mut sim = SensorSim::new(&s, SensorNoise::default(), 7);
        let (ba, bg) = sim.initial_biases();
        assert!(ba.norm() > 0.0);
        assert!(bg.norm() > 0.0);
        let steps = sim.run();
        assert_relative_eq!(steps[0].true_accel_bias, ba, epsilon = 1e-15);
        assert_relative_eq!(steps[0].true_gyro_bias, bg, epsilon = 1e-15);
    }

    #[test]
    fn bias_random_walk_moves_the_bias() {
        let s = Scenario::static_hold(60.0);
        let noise = SensorNoise {
            imu: ImuNoise {
                accel_bias_rw: 1e-3,
                ..ImuNoise::default()
            },
            ..SensorNoise::default()
        };
        let mut sim = SensorSim::new(&s, noise, 11);
        let steps = sim.run();
        let first = steps.first().unwrap().true_accel_bias;
        let last = steps.last().unwrap().true_accel_bias;
        assert!((last - first).norm() > 0.0);
    }

    #[test]
    fn initial_state_sample_leaves_bias_estimates_at_zero() {
        let s = Scenario::figure_eight(5.0);
        let mut sim = SensorSim::new(&s, SensorNoise::default(), 5);
        let init = sim.sample_initial_state(&FilterConfig::default());
        assert_eq!(init.accel_bias, Vector3::zeros());
        assert_eq!(init.gyro_bias, Vector3::zeros());
        // Perturbed away from truth, but not absurdly so.
        let truth = s.truth_at(0.0);
        assert!((init.pos - truth.pos).norm() > 0.0);
        assert!((init.pos - truth.pos).norm() < 60.0);
    }
}
