#!/usr/bin/env python3
"""Plot the CSV that examples/run_sim writes.

Generate the inputs first:

    cargo run --release --example run_sim -- --out results_figure_eight.csv
    cargo run --release --example run_sim -- --outage 120:180 --out results_outage.csv
    python scripts/plot_results.py

Only numpy and matplotlib are needed. The Rust side stays dependency-free for
plotting on purpose -- a plotting crate would have dragged in a font stack for
five pictures.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Keep the figures readable at README width rather than at print size.
plt.rcParams.update({
    "figure.dpi": 110,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

TRUTH = "#1b3a5c"
EST = "#c1440e"
SIGMA = "#8899aa"
OUTAGE = "#f0c9a0"


def load(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    # Matplotlib stamps its own version and a timestamp into the PNG by
    # default, which makes the file churn on every regeneration even when the
    # picture is identical. Suppressing both keeps the diffs honest.
    fig.savefig(path, bbox_inches="tight",
                metadata={"Software": None, "Creation Time": None})
    plt.close(fig)
    print("wrote", path)


def plot_ground_track(d, outdir):
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot(d["pos_e_true"], d["pos_n_true"], color=TRUTH, lw=1.6, label="truth")
    ax.plot(d["pos_e_est"], d["pos_n_est"], color=EST, lw=1.0, ls="--", label="estimate")
    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    ax.set_title("Ground track, 300 s climbing figure eight")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper right")
    save(fig, outdir, "ground_track.png")


def plot_position_error(d, outdir):
    axes_spec = [("pos_n", "north"), ("pos_e", "east"), ("pos_d", "down")]
    fig, axs = plt.subplots(3, 1, figsize=(8.0, 6.0), sharex=True)
    for ax, (key, label) in zip(axs, axes_spec):
        err = d["err_" + key]
        sigma = d["sigma_" + key]
        ax.fill_between(d["t"], -3 * sigma, 3 * sigma, color=SIGMA, alpha=0.35,
                        label="filter $\\pm 3\\sigma$")
        ax.plot(d["t"], err, color=EST, lw=0.8, label="error")
        ax.set_ylabel(f"{label} [m]")
        ax.axhline(0.0, color="k", lw=0.5, alpha=0.4)
    axs[0].set_title("Position error against the reported covariance")
    axs[0].legend(loc="upper right", ncol=2)
    axs[-1].set_xlabel("time [s]")
    save(fig, outdir, "position_error.png")


def plot_outage(nominal, outage, window, outdir):
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    if window:
        ax.axvspan(window[0], window[1], color=OUTAGE, alpha=0.6,
                   label="GNSS withheld")
    for data, color, label in ((nominal, TRUTH, "continuous GNSS"),
                               (outage, EST, "60 s outage")):
        horiz = np.hypot(data["err_pos_n"], data["err_pos_e"])
        ax.plot(data["t"], horiz, color=color, lw=0.9, label=label)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("horizontal error [m]")
    ax.set_title("Inertial dead reckoning through a GNSS outage")
    ax.legend(loc="upper left")
    save(fig, outdir, "outage.png")


def plot_bias_convergence(d, outdir):
    fig, axs = plt.subplots(2, 1, figsize=(8.0, 5.0), sharex=True)
    for axis, comp in zip("xyz", "xyz"):
        axs[0].plot(d["t"], d[f"err_ba_{comp}"], lw=0.9, label=f"$b_a$ {axis}")
        axs[1].plot(d["t"], np.degrees(d[f"err_bg_{comp}"]) * 3600.0, lw=0.9,
                    label=f"$b_g$ {axis}")
    axs[0].set_ylabel("accel bias error [m/s$^2$]")
    axs[1].set_ylabel("gyro bias error [deg/hr]")
    axs[1].set_xlabel("time [s]")
    axs[0].set_title("Bias estimation error, starting from a zero guess")
    for ax in axs:
        ax.axhline(0.0, color="k", lw=0.5, alpha=0.4)
        ax.legend(loc="upper right", ncol=3)
    save(fig, outdir, "bias_convergence.png")


def plot_nees(d, outdir):
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    nees = d["nees"]
    ax.plot(d["t"], nees, color=EST, lw=0.6, alpha=0.8, label="NEES")

    # A 200-sample boxcar is about 10 s at the logged rate; the raw statistic is
    # far too noisy to read a trend off.
    win = min(200, max(1, len(nees) // 20))
    smooth = np.convolve(nees, np.ones(win) / win, mode="valid")
    ax.plot(d["t"][win - 1:], smooth, color=TRUTH, lw=1.6,
            label=f"{win}-sample mean")

    ax.axhline(15.0, color="k", ls="--", lw=1.0, label="expected (15 dof)")
    ax.set_ylim(0, max(45.0, float(np.percentile(nees, 99.5))))
    ax.set_xlabel("time [s]")
    ax.set_ylabel("NEES")
    ax.set_title("Full-state NEES: is the covariance believable?")
    ax.legend(loc="upper right", ncol=2)
    save(fig, outdir, "nees.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nominal", default="results_figure_eight.csv")
    ap.add_argument("--outage", default="results_outage.csv")
    ap.add_argument("--outage-window", nargs=2, type=float, default=[120.0, 180.0])
    ap.add_argument("--outdir", default=os.path.join("docs", "img"))
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    nominal = load(args.nominal)

    plot_ground_track(nominal, args.outdir)
    plot_position_error(nominal, args.outdir)
    plot_bias_convergence(nominal, args.outdir)
    plot_nees(nominal, args.outdir)

    if os.path.exists(args.outage):
        plot_outage(nominal, load(args.outage), args.outage_window, args.outdir)
    else:
        print("skipping outage plot,", args.outage, "not found")


if __name__ == "__main__":
    main()
