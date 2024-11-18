//! Run the filter over a simulated trajectory and write a CSV of the result.
//!
//! ```text
//! cargo run --release --example run_sim -- --duration 300 --seed 42 --out results.csv
//! cargo run --release --example run_sim -- --outage 120:180 --out outage.csv
//! cargo run --release --example run_sim -- --monte-carlo 200
//! ```

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use nav_fusion::attitude::{attitude_error, to_euler};
use nav_fusion::eskf::{Eskf, FilterConfig, ImuNoise, STATE_DIM};
use nav_fusion::metrics::{anees_bounds, ErrorStats, BLOCKS};
use nav_fusion::sim::{Scenario, SensorNoise, SensorSim};

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ScenarioArg {
    /// Climbing figure eight -- the case where everything is observable.
    FigureEight,
    /// Parked. Heading never becomes observable.
    Static,
    /// Constant velocity due north.
    Straight,
}

#[derive(Parser, Debug)]
#[command(
    about = "Simulate a GNSS/INS run and report filter accuracy and consistency",
    long_about = None
)]
struct Args {
    /// Trajectory to fly.
    #[arg(long, value_enum, default_value_t = ScenarioArg::FigureEight)]
    scenario: ScenarioArg,

    /// Run length, seconds.
    #[arg(long, default_value_t = 300.0)]
    duration: f64,

    /// RNG seed. The same seed reproduces the run exactly.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Withhold GNSS over a window, as `START:END` in seconds.
    #[arg(long, value_parser = parse_outage)]
    outage: Option<(f64, f64)>,

    /// Where to write the per-epoch CSV. Omit to skip the file.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Log every Nth epoch, to keep the CSV a sane size.
    #[arg(long, default_value_t = 10)]
    decimate: usize,

    /// Instead of one run, average over N seeds and report the ANEES.
    #[arg(long)]
    monte_carlo: Option<usize>,
}

fn parse_outage(s: &str) -> Result<(f64, f64), String> {
    let (a, b) = s
        .split_once(':')
        .ok_or_else(|| format!("expected START:END, got `{s}`"))?;
    let start: f64 = a.trim().parse().map_err(|_| format!("bad start `{a}`"))?;
    let end: f64 = b.trim().parse().map_err(|_| format!("bad end `{b}`"))?;
    if end < start {
        return Err(format!("outage end {end} is before start {start}"));
    }
    Ok((start, end))
}

fn build_scenario(args: &Args) -> Scenario {
    let base = match args.scenario {
        ScenarioArg::FigureEight => Scenario::figure_eight(args.duration),
        ScenarioArg::Static => Scenario::static_hold(args.duration),
        ScenarioArg::Straight => Scenario::straight_and_level(args.duration, 55.0),
    };
    match args.outage {
        Some((a, b)) => base.with_outage(a, b),
        None => base,
    }
}

/// Fly one run. Returns the error statistics, and optionally the CSV rows.
fn fly(
    scenario: &Scenario,
    seed: u64,
    collect_rows: Option<usize>,
) -> (ErrorStats, Vec<String>, usize) {
    let cfg = FilterConfig::default();
    let noise = SensorNoise::default();
    let mut sim = SensorSim::new(scenario, noise, seed);
    let init = sim.sample_initial_state(&cfg);
    let mut filter = Eskf::new(init, cfg, ImuNoise::default());

    let mut stats = ErrorStats::new();
    let mut rows = Vec::new();
    let mut rejected = 0usize;

    for (i, step) in sim.run().iter().enumerate() {
        filter.propagate(&step.imu, step.dt);
        let mut had_fix = false;
        if let Some(fix) = step.gnss {
            let out = filter.update_gnss(&fix, &noise.gnss);
            had_fix = true;
            if !out.accepted {
                rejected += 1;
            }
        }

        let truth = step.truth_state();
        stats.push(&filter, &truth);

        if let Some(decimate) = collect_rows {
            if i % decimate == 0 {
                rows.push(csv_row(&filter, step, had_fix));
            }
        }
    }
    (stats, rows, rejected)
}

fn csv_row(filter: &Eskf, step: &nav_fusion::sim::SimStep, had_fix: bool) -> String {
    let est = filter.state();
    let truth = step.truth_state();

    let pos_err = est.pos - truth.pos;
    let vel_err = est.vel - truth.vel;
    // Body-axis rotation error, which is the quantity the covariance describes.
    let att_err = attitude_error(&est.att, &truth.att);

    let (r_t, p_t, y_t) = to_euler(&truth.att);
    let (r_e, p_e, y_e) = to_euler(&est.att);

    let ps = filter.pos_sigma();
    let vs = filter.vel_sigma();
    let a_s = filter.att_sigma();

    let ba_err = est.accel_bias - truth.accel_bias;
    let bg_err = est.gyro_bias - truth.gyro_bias;

    let mut f = Vec::with_capacity(48);
    f.push(step.t);
    f.extend([truth.pos.x, truth.pos.y, truth.pos.z]);
    f.extend([est.pos.x, est.pos.y, est.pos.z]);
    f.extend([truth.vel.x, truth.vel.y, truth.vel.z]);
    f.extend([est.vel.x, est.vel.y, est.vel.z]);
    f.extend([r_t.to_degrees(), p_t.to_degrees(), y_t.to_degrees()]);
    f.extend([r_e.to_degrees(), p_e.to_degrees(), y_e.to_degrees()]);
    f.extend([pos_err.x, pos_err.y, pos_err.z]);
    f.extend([vel_err.x, vel_err.y, vel_err.z]);
    f.extend([
        att_err.x.to_degrees(),
        att_err.y.to_degrees(),
        att_err.z.to_degrees(),
    ]);
    f.extend([ps.x, ps.y, ps.z]);
    f.extend([vs.x, vs.y, vs.z]);
    f.extend([a_s.x.to_degrees(), a_s.y.to_degrees(), a_s.z.to_degrees()]);
    f.extend([ba_err.x, ba_err.y, ba_err.z]);
    f.extend([bg_err.x, bg_err.y, bg_err.z]);
    f.push(nav_fusion::metrics::nees(filter, &truth).unwrap_or(f64::NAN));

    let mut s: String = f
        .iter()
        .map(|x| format!("{x:.6}"))
        .collect::<Vec<_>>()
        .join(",");
    s.push(',');
    s.push(if had_fix { '1' } else { '0' });
    s
}

const CSV_HEADER: &str = "t,\
pos_n_true,pos_e_true,pos_d_true,pos_n_est,pos_e_est,pos_d_est,\
vel_n_true,vel_e_true,vel_d_true,vel_n_est,vel_e_est,vel_d_est,\
roll_true,pitch_true,yaw_true,roll_est,pitch_est,yaw_est,\
err_pos_n,err_pos_e,err_pos_d,err_vel_n,err_vel_e,err_vel_d,\
err_att_x,err_att_y,err_att_z,\
sigma_pos_n,sigma_pos_e,sigma_pos_d,sigma_vel_n,sigma_vel_e,sigma_vel_d,\
sigma_att_x,sigma_att_y,sigma_att_z,\
err_ba_x,err_ba_y,err_ba_z,err_bg_x,err_bg_y,err_bg_z,\
nees,gnss_update";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let scenario = build_scenario(&args);

    if let Some(runs) = args.monte_carlo {
        run_monte_carlo(&scenario, runs, args.seed);
        return Ok(());
    }

    let decimate = args.decimate.max(1);
    let (stats, rows, rejected) = fly(&scenario, args.seed, Some(decimate));

    println!("scenario     {:?}, {:.0} s", args.scenario, args.duration);
    if let Some((a, b)) = args.outage {
        println!("gnss outage  {a:.0} s to {b:.0} s");
    }
    println!("seed         {}", args.seed);
    println!("epochs       {}", stats.samples());
    println!();
    println!(
        "position RMSE   horizontal {:.3} m, vertical {:.3} m",
        stats.horizontal_pos_rmse(),
        stats.vertical_pos_rmse()
    );
    let v = stats.vel_rmse();
    println!(
        "velocity RMSE   n {:.4}  e {:.4}  d {:.4} m/s",
        v.x, v.y, v.z
    );
    let a = stats.att_rmse_deg();
    println!(
        "attitude RMSE   x {:.4}  y {:.4}  z {:.4} deg",
        a.x, a.y, a.z
    );
    println!();
    println!(
        "mean NEES       {:.2} (expected {STATE_DIM})",
        stats.mean_nees()
    );
    println!(
        "mean pos NEES   {:.2} (expected 3)",
        stats.mean_position_nees()
    );
    if rejected > 0 {
        println!("gated fixes     {rejected}");
    }

    if let Some(path) = &args.out {
        let mut w = BufWriter::new(File::create(path)?);
        writeln!(w, "{CSV_HEADER}")?;
        for row in &rows {
            writeln!(w, "{row}")?;
        }
        w.flush()?;
        println!("\nwrote {} rows to {}", rows.len(), path.display());
    }

    Ok(())
}

fn run_monte_carlo(scenario: &Scenario, runs: usize, base_seed: u64) {
    let mut nees_sum = 0.0;
    let mut block_sum = [0.0f64; 5];
    let mut horiz_sum = 0.0;
    let mut worst_horiz = 0.0f64;

    for i in 0..runs {
        let (stats, _, _) = fly(scenario, base_seed + i as u64, None);
        nees_sum += stats.mean_nees();
        for (acc, v) in block_sum.iter_mut().zip(stats.mean_block_nees()) {
            *acc += v;
        }
        horiz_sum += stats.horizontal_pos_rmse();
        worst_horiz = worst_horiz.max(stats.horizontal_pos_rmse());
    }

    let n = runs as f64;
    let (lo, hi) = anees_bounds(STATE_DIM, runs);
    let (blo, bhi) = anees_bounds(3, runs);

    println!("monte carlo over {runs} seeds\n");
    println!("mean horizontal RMSE  {:.3} m", horiz_sum / n);
    println!("worst horizontal RMSE {worst_horiz:.3} m");
    println!();
    println!(
        "ANEES full (15 dof)  {:.2}   95% band [{lo:.2}, {hi:.2}]  {}",
        nees_sum / n,
        verdict(nees_sum / n, lo, hi)
    );
    println!("\nper-block ANEES (3 dof each, 95% band [{blo:.2}, {bhi:.2}])");
    for ((name, _), sum) in BLOCKS.iter().zip(block_sum) {
        let value = sum / n;
        println!("  {name:<11} {value:8.2}   {}", verdict(value, blo, bhi));
    }
}

fn verdict(value: f64, lo: f64, hi: f64) -> &'static str {
    if value < lo {
        "conservative"
    } else if value > hi {
        "OVERCONFIDENT"
    } else {
        "consistent"
    }
}
