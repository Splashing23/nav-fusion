//! Throughput of the filter's hot paths.
//!
//! The number that matters for an embedded target is how much of the IMU budget
//! one propagate step eats. At 200 Hz there are 5 ms between samples, so
//! anything in the low microseconds leaves the whole budget for the application.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use nalgebra::Vector3;
use nav_fusion::eskf::{Eskf, FilterConfig, GnssNoise, ImuNoise};
use nav_fusion::sim::{Scenario, SensorNoise, SensorSim};
use nav_fusion::types::{GnssFix, ImuSample, NavState, GRAVITY};

fn sample_filter() -> Eskf {
    Eskf::new(
        NavState::identity(),
        FilterConfig::default(),
        ImuNoise::default(),
    )
}

fn imu_sample() -> ImuSample {
    ImuSample {
        t: 0.0,
        accel: Vector3::new(0.4, -0.9, -GRAVITY + 0.2),
        gyro: Vector3::new(0.03, 0.02, 0.09),
    }
}

fn propagate(c: &mut Criterion) {
    let mut filter = sample_filter();
    let imu = imu_sample();
    c.bench_function("propagate 1 imu sample", |b| {
        b.iter(|| filter.propagate(black_box(&imu), black_box(0.005)))
    });
}

fn update(c: &mut Criterion) {
    let noise = GnssNoise::default();
    let fix = GnssFix {
        t: 0.0,
        pos_ned: Vector3::new(1.2, -0.4, 0.7),
        vel_ned: Vector3::new(0.02, 0.01, -0.01),
    };
    c.bench_function("gnss update", |b| {
        // A fresh filter each iteration: after a few thousand updates the
        // covariance settles and the numbers stop being representative of a
        // filter that is actually correcting anything.
        b.iter_batched(
            sample_filter,
            |mut f| f.update_gnss(black_box(&fix), black_box(&noise)),
            criterion::BatchSize::SmallInput,
        )
    });
}

fn full_run(c: &mut Criterion) {
    let scenario = Scenario::figure_eight(60.0);
    let steps = SensorSim::new(&scenario, SensorNoise::default(), 42).run();
    let gnss_noise = GnssNoise::default();

    let mut group = c.benchmark_group("end to end");
    group.sample_size(20);
    group.bench_function("60 s at 200 Hz", |b| {
        b.iter(|| {
            let mut filter = sample_filter();
            for step in &steps {
                filter.propagate(&step.imu, step.dt);
                if let Some(fix) = step.gnss {
                    filter.update_gnss(&fix, &gnss_noise);
                }
            }
            black_box(filter.state().pos)
        })
    });
    group.finish();
}

criterion_group!(benches, propagate, update, full_run);
criterion_main!(benches);
