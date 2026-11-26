"""Replay a truck CSV from rest and plot the logged and PWM-predicted motion.

Put this script next to pwm_model.py and pwm_weights.npz. Requires NumPy and
Matplotlib. Run: python plot_pwm_replay.py estimated_state_exp_8.csv --show
"""
import argparse
from pathlib import Path

import numpy as np

from pwm_model import PWMModel


def predict_from_pwm(time_s, pwm):
    """At row k+1, report the effect of the PWM held over interval [k, k+1)."""
    if len(pwm) != len(time_s) or len(pwm) < 2:
        raise ValueError("Need at least two timestamps and one PWM value per row.")
    dt = np.diff(time_s)
    if not np.isfinite(pwm).all() or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("PWM must be finite and timestamps must be finite and strictly increasing.")

    model = PWMModel()  # Default evaluated weights, initial pitch rate and speed both zero.
    rate = np.empty(len(pwm))
    speed = np.empty(len(pwm))
    rate[0], speed[0] = model.state
    for k, h in enumerate(dt):
        rate[k + 1], speed[k + 1] = model.step(pwm[k], dt=h)
    return rate, speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, help="PNG path (default: CSV stem + _comparison.png in the current directory)")
    parser.add_argument("--show", action="store_true", help="Also open an interactive plot window")
    args = parser.parse_args()
    output = args.output or Path(f"{args.csv.stem}_comparison.png")
    if output.suffix.lower() != ".png":
        parser.error("--output must be a PNG path.")

    columns = ("mcu_sample_time", "pwm", "pitch_rate", "velocity")
    data = np.genfromtxt(args.csv, delimiter=",", names=True, usecols=columns, ndmin=1)
    if data.size < 2:
        parser.error("The recording must have at least two samples.")
    time_us = data["mcu_sample_time"]
    time_s = (time_us - time_us[0]) / 1e6
    pwm = data["pwm"]
    pred_rate, pred_speed = predict_from_pwm(time_s, pwm)

    # The CSV state estimates are used only for the comparison.
    ref_rate = data["pitch_rate"]
    ref_speed = np.abs(data["velocity"])  # Model output is forward speed magnitude.
    if not (np.isfinite(ref_rate).all() and np.isfinite(ref_speed).all()):
        parser.error("The logged pitch rate and velocity must be finite for full-run RMSE.")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10.8, 7.3), sharex=True,
                             gridspec_kw={"height_ratios": (1.35, 1.35, 0.65)})
    fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.09, hspace=0.36)
    name = args.csv.stem
    if name.startswith("estimated_state_exp_"):
        name = "Experiment " + name[len("estimated_state_exp_"):]
    fig.suptitle(f"{name}  |  Recorded and predicted motion", x=0.10, y=0.97,
                 ha="left", fontsize=18, fontweight="semibold")
    panels = [(axes[0], ref_speed, pred_speed, "Forward speed", "m/s"),
              (axes[1], ref_rate, pred_rate, "Pitch rate", "rad/s")]
    for ax, logged, pred, label, unit in panels:
        rmse = np.sqrt(np.mean((pred - logged)**2))
        ax.plot(time_s, logged, color="#183a51", lw=1.7, label="Logged state estimate")
        ax.plot(time_s, pred, color="#bf4c20", lw=1.7, ls="--", label="PWM model")
        ax.set_ylabel(unit)
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold")
        ax.set_title(f"RMSE  {rmse:.3f} {unit}", loc="right", fontsize=10, color="#445b64")
        print(f"{label} RMSE = {rmse:.6f} {unit}")

    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.096, 0.922), ncol=2, frameon=False)
    axes[2].step(time_s, pwm, where="post", color="#21736b", lw=1.35)
    axes[2].set_title("Applied PWM", loc="left", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("µs")
    axes[2].set_xlabel("Time from first MCU sample (s)")
    axes[2].set_xlim(time_s[0], time_s[-1])
    for ax in axes:
        ax.grid(axis="y", color="#dbe3e6", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)

    fig.savefig(output, dpi=175)
    print(f"{len(time_s)} samples over {time_s[-1]:.3f} s. Saved {output.resolve()}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
