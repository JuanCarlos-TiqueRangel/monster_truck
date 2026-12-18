import glob
import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

# Plots of one block of episodes:   python3 plot_episodes.py [log folder] [episode stamp for the RLS test]
# (the RLS test uses the last episode in EPISODES unless a stamp is given)
# Put this file next to the logs/ and rls/ folders. Reads episode_<stamp>.csv, plan_<stamp>.csv and gp_<stamp>.pt
# from logs/ (or the folder given); shows fig1 ... fig5 (SAVE = True: saves them in <log folder>/figs instead).
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs/exp_gp_obsNF65_A75")
RLS_DIR = os.path.join(HERE, "rls")
sys.path.insert(0, RLS_DIR)
import rls

SAVE = False                                     # True: PNGs in <log folder>/figs; False: only show the windows
EPISODES = (1, 10)                                  # (first, last) episode to use, both included, e.g. (0, 12); None = all
                                                 # numbered from 0 in time order (file name), the same in every plot
GOAL_X = 2.4                                     # success: the truck reaches x = 2.8 m
ZONE = (1.2, 2.0)                                # obstacle zone, for the analysis only (m)
AHEAD = 20                                       # plan step compared with the measurement
PLAN_DT = 0.02                                   # MPPI step (s): 20 steps = 0.4 s ahead
ROLL = 5                                         # episodes in the rolling success rate
WHEELIE = (-65.0, -50.0)                         # firmware wheelie band (deg): the PID copy drives the ESC there
SLICES = [("level", -3.0), ("wheelie", -58.0)]   # GP slices along x: pitch (deg), with v SLICE_V, rate 0, SLICE_PWM
SLICE_V = 1.0
SLICE_PWM = 1600.0
X_GRID = np.linspace(0.0, 3.5, 141)
X_BINS = np.linspace(0.0, 3.5, 36)
BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREY = "#999999"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


# ------------------------------------------------------------------ episodes
def stamp_of(path):
    name = os.path.basename(path)
    stamp = name.split("_", 1)[1].rsplit(".", 1)[0]
    return stamp


def column(eps, key):
    vals = []
    for ep in eps:
        vals.append(ep[key])
    arr = np.array(vals, dtype=float)
    return arr


def first_time(t, x, level):
    i = np.flatnonzero(x >= level)
    t_first = np.nan
    if len(i) > 0:
        t_first = t[i[0]]
    return t_first


def median_or_nan(e):
    m = np.nan
    if len(e) > 0:
        m = np.median(e)
    return m


def summarize(d):
    """Adds s (ESP32 time, wrap removed) and time (s from the first throttle) to d; returns the episode's numbers."""
    raw = d["mcu_time_us"].to_numpy()
    d["s"] = ((raw - raw[0]) % 2 ** 32) * 1e-6
    moving = np.flatnonzero(d["pwm"].to_numpy() != 1500)
    k0 = 0
    if len(moving) > 0:
        k0 = moving[0]
    d["time"] = d["s"] - d["s"].to_numpy()[k0]
    t = d["time"].to_numpy()
    x = d["x"].to_numpy()
    in_zone = (t >= 0.0) & (x >= ZONE[0]) & (x < ZONE[1])
    ep = {"k0": k0, "max_x": x.max(), "success": x.max() >= GOAL_X,
          "flipped": np.abs(np.degrees(d["pitch"].to_numpy())).max() > 90.0,
          "t_in": first_time(t, x, ZONE[0]), "t_out": first_time(t, x, ZONE[1]), "t_goal": first_time(t, x, GOAL_X),
          "t_zone": in_zone.sum() * np.median(np.diff(t))}
    return ep


def plan_errors(d, k0, path):
    """Median |MPPI prediction AHEAD steps ahead - measured| over the run and in the obstacle zone (where x was
    when the plan was made)."""
    err = {"v_err": np.nan, "v_err_zone": np.nan, "pitch_err": np.nan, "pitch_err_zone": np.nan}
    if not os.path.exists(path):
        return err
    p = pd.read_csv(path)
    te = d["s"].to_numpy()
    tp = ((p["mcu_time_us"].to_numpy() - d["mcu_time_us"].to_numpy()[0]) % 2 ** 32) * 1e-6
    tf = tp + AHEAD * PLAN_DT
    x_now = np.interp(tp, te, d["x"].to_numpy())
    ev = np.abs(p["v%d" % AHEAD].to_numpy() - np.interp(tf, te, d["v"].to_numpy()))
    ep = np.degrees(np.abs(p["pitch%d" % AHEAD].to_numpy() - np.interp(tf, te, d["pitch"].to_numpy())))
    run = (tp >= te[k0]) & (tf <= te[-1])
    zone = run & (x_now >= ZONE[0]) & (x_now < ZONE[1])
    err["v_err"] = median_or_nan(ev[run])
    err["v_err_zone"] = median_or_nan(ev[zone])
    err["pitch_err"] = median_or_nan(ep[run])
    err["pitch_err_zone"] = median_or_nan(ep[zone])
    return err


def in_range(num):
    keep = EPISODES is None or EPISODES[0] <= num <= EPISODES[1]
    return keep


def load_block(folder):
    """Episodes in EPISODES, numbered from 0 by file order (an empty log keeps its number but is skipped)."""
    eps = []
    paths = sorted(glob.glob(os.path.join(folder, "episode_*.csv")))
    for num in range(len(paths)):
        if not in_range(num):
            continue
        d = pd.read_csv(paths[num])
        if len(d) < 2:
            continue
        ep = summarize(d)
        ep["num"] = num
        ep["d"] = d
        ep["stamp"] = stamp_of(paths[num])
        ep.update(plan_errors(d, ep["k0"], os.path.join(folder, "plan_" + ep["stamp"] + ".csv")))
        eps.append(ep)
    return eps


def gp_numbers(folder):
    """{episode number: gp file} for the GPs in EPISODES; a GP belongs to the last episode saved at or before it."""
    stamps = []
    for path in sorted(glob.glob(os.path.join(folder, "episode_*.csv"))):
        stamps.append(stamp_of(path))
    gps = {}
    for path in sorted(glob.glob(os.path.join(folder, "gp_*.pt"))):
        num = int(np.searchsorted(np.array(stamps), stamp_of(path), side="right")) - 1
        if num >= 0 and in_range(num):
            gps[num] = path
    return gps


def print_table(eps):
    print("ep  stamp            max x  success  flip  t 2.8 m  v err run (zone)  pitch err run (zone)")
    for e in eps:
        print("%2d  %s  %5.2f  %7s  %4s  %7.2f  %5.2f (%5.2f)      %6.1f (%6.1f)" % (
            e["num"], e["stamp"], e["max_x"], e["success"], e["flipped"], e["t_goal"], e["v_err"], e["v_err_zone"],
            e["pitch_err"], e["pitch_err_zone"]))
    print("success %d / %d" % (column(eps, "success").sum(), len(eps)))


# ------------------------------------------------------------------ GP (mean of the saved SVGPRegressor state)
def softplus(z):
    y = np.log1p(np.exp(z))
    return y


def matern32(A, B, ls, sf):
    r = np.sqrt((((A[:, None, :] - B[None, :, :]) / ls) ** 2).sum(axis=-1))
    k = sf * (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)
    return k


def load_gp(path):
    """gpytorch's whitened variational mean: f = c + K(x, Z) L^-T m, y = y_mean + y_std f.
    Inputs [x, v, theta, omega, PWM], outputs [v_dot, omega_dot] residuals of the RLS."""
    s = torch.load(path, map_location="cpu", weights_only=True)
    gp = {"x_mean": s["x_mean"].double().numpy(), "x_std": s["x_std"].double().numpy(),
          "y_mean": s["y_mean"].double().numpy(), "y_std": s["y_std"].double().numpy(),
          "X": s["X_train"].double().numpy(), "out": []}
    for m in s["models"]:
        Z = m["variational_strategy.inducing_points"].double().numpy()
        ls = softplus(m["covar_module.base_kernel.raw_lengthscale"].double().numpy().ravel())
        sf = softplus(m["covar_module.raw_outputscale"].double().item())
        L = np.linalg.cholesky(matern32(Z, Z, ls, sf) + 1e-6 * np.eye(len(Z)))
        m_u = m["variational_strategy._variational_distribution.variational_mean"].double().numpy()
        gp["out"].append({"Z": Z, "ls": ls, "sf": sf, "c": m["mean_module.raw_constant"].item(),
                          "alpha": np.linalg.solve(L.T, m_u)})
    return gp


def gp_mean(gp, X):
    Xn = (X - gp["x_mean"]) / gp["x_std"]
    y = np.zeros((len(X), 2))
    for j in range(2):
        o = gp["out"][j]
        f = o["c"] + matern32(Xn, o["Z"], o["ls"], o["sf"]) @ o["alpha"]
        y[:, j] = gp["y_mean"][j] + gp["y_std"][j] * f
    return y


def gp_for(stamp, gp_paths):
    """The GP saved with this episode, else the latest one before it."""
    path = None
    for p in gp_paths:
        if stamp_of(p) <= stamp:
            path = p
    return path


# ------------------------------------------------------------------ whole-signal simulation of the two RLS
def deriv(s, h, a, g):
    v_dot, w_dot = rls.accel(s[1], s[2], s[3], h, a)
    ds = np.array([s[1], v_dot + g[0], s[3], w_dot + g[1]])
    return ds


def rk4(s, h, a, g):
    dt = rls.DT
    k1 = deriv(s, h, a, g)
    k2 = deriv(s + 0.5 * dt * k1, h, a, g)
    k3 = deriv(s + 0.5 * dt * k2, h, a, g)
    k4 = deriv(s + dt * k3, h, a, g)
    s_next = s + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return s_next


def simulate(d, k0, a, gp):
    """From the first logged state, with the logged PWM, except in the wheelie band after the start, where the
    firmware PID copy runs on the simulated pitch. RK4 per sample; the GP (if any) is added once per step.
    Stops if the simulated truck flips (|pitch| > 180 deg)."""
    n = len(d)
    pwm_log = d["pwm"].to_numpy()
    ref = d["ref_cmd_deg"].to_numpy()
    ms = d["s"].to_numpy() * 1000.0
    s = d[["x", "v", "pitch", "pitch_rate"]].to_numpy()[0].copy()
    pid = rls.FirmwarePID(rls.FirmwareConfig(flip_deg=-150.0))
    h = np.full(6, 1500.0)
    states = np.full((n, 4), np.nan)
    pwm = np.full(n, np.nan)
    for k in range(n):
        if abs(s[2]) > np.pi:
            break
        states[k] = s
        in_band = k >= k0 and WHEELIE[0] <= ref[k] <= WHEELIE[1]
        ref_pid = 0.0
        if in_band:
            ref_pid = ref[k]
        pwm_pid = pid.step(np.degrees(s[2]), ms[k], s[3], ref_pid)
        pwm[k] = pwm_log[k]
        if in_band:
            pwm[k] = pwm_pid
        h = np.concatenate([[pwm[k]], h[:-1]])
        g = np.zeros(2)
        if gp is not None:
            g = gp_mean(gp, np.array([[s[0], s[1], s[2], s[3], pwm[k]]]))[0]
        s = rk4(s, h, a, g)
    return states, pwm


# ------------------------------------------------------------------ figures
def episode_axis(ax):
    ax.set_xlabel("episode")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(x=0.04)


def fig_learning(eps):
    n = column(eps, "num")
    ok = column(eps, "success") > 0
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True, layout="constrained")
    rows = [("v_err", "speed error (m/s)", "a   MPPI's speed 0.4 s ahead vs measured"),
            ("pitch_err", "pitch error (deg)", "b   MPPI's pitch 0.4 s ahead vs measured")]
    for i in range(2):
        key, ylabel, title = rows[i]
        axs[i].plot(n, column(eps, key), "o-", color=GREY, ms=4, lw=1, label="whole run")
        axs[i].plot(n, column(eps, key + "_zone"), "o-", color=BLUE, ms=4, lw=1.5,
                    label="obstacle zone, x %.1f–%.1f m" % ZONE)
        axs[i].set_ylabel(ylabel)
        axs[i].set_title(title)
        axs[i].set_ylim(bottom=0)
    axs[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, title="median error")
    t_zone = column(eps, "t_zone")
    axs[2].bar(n[ok], t_zone[ok], color=BLUE, width=0.7, label="reached")
    axs[2].bar(n[~ok], t_zone[~ok], color=GREY, width=0.7, label="did not")
    axs[2].set_ylabel("time (s)")
    axs[2].set_title("c   Time spent in the obstacle zone")
    axs[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2)
    episode_axis(axs[2])
    return fig


def fig_success(eps):
    n = column(eps, "num")
    ok = column(eps, "success") > 0
    flip = column(eps, "flipped") > 0
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 7.4), height_ratios=[1.5, 1, 1], layout="constrained")
    cmap = plt.get_cmap("viridis")
    norm = Normalize(n[0] - 0.5, n[-1] + 0.5)
    for i in range(len(eps)):
        d = eps[i]["d"]
        axs[0].plot(d["time"], d["x"], color=cmap(norm(n[i])), lw=1)
    axs[0].axhline(GOAL_X, color="black", ls="--", lw=1.2, zorder=5)
    # axs[0].text(0.01, GOAL_X, "success: x ≥ %.1f m" % GOAL_X, transform=axs[0].get_yaxis_transform(),
    #             va="bottom", fontsize=8)
    axs[0].set_xlim(left=-0.5)
    axs[0].set_xlabel("time since the first throttle (s)")
    axs[0].set_ylabel("x (m)")
    axs[0].set_title("a   Position in every episode")
    fig.colorbar(ScalarMappable(norm, cmap), ax=axs[0], label="episode", aspect=15)

    max_x = column(eps, "max_x")
    axs[1].axhline(GOAL_X, color="black", ls="--", lw=1.2)
    axs[1].plot(n[ok], max_x[ok], "o", color=BLUE, ms=5, label="success")
    axs[1].plot(n[~ok], max_x[~ok], "o", mfc="white", mec=GREY, ms=5, label="failure")
    axs[1].plot(n[flip], max_x[flip], "x", color=RED, ms=8, mew=1.5, label="flipped (|pitch| > 90°)")
    axs[1].set_ylabel("farthest x (m)")
    axs[1].set_title("b   Farthest position per episode")
    axs[1].legend(loc="lower right", ncols=3)
    episode_axis(axs[1])

    cum = np.cumsum(ok) / np.arange(1, len(eps) + 1) * 100.0
    roll = np.zeros(len(eps))
    for i in range(len(eps)):
        roll[i] = ok[max(0, i - ROLL + 1):i + 1].mean() * 100.0
    axs[2].plot(n, cum, "o-", color=BLUE, ms=4, lw=1.5, label="cumulative")
    axs[2].plot(n, roll, "s-", color=ORANGE, ms=4, lw=1, label="last %d episodes" % ROLL)
    axs[2].set_ylim(-3, 103)
    axs[2].set_ylabel("success rate (%)")
    #axs[2].set_title("c   Success rate (x ≥ %.1f m)" % GOAL_X)
    axs[2].legend(loc="lower right", ncols=2)
    episode_axis(axs[2])
    return fig


def fig_time(eps):
    n = column(eps, "num")
    ok = column(eps, "success") > 0
    t_in = column(eps, "t_in")
    t_out = column(eps, "t_out")
    t_goal = column(eps, "t_goal")
    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    ax.bar(n[ok], t_in[ok], width=0.7, color="#BBBBBB", label="to the obstacle (x < %.1f m)" % ZONE[0])
    ax.bar(n[ok], t_out[ok] - t_in[ok], bottom=t_in[ok], width=0.7, color=ORANGE,
           label="over the obstacle (x %.1f–%.1f m)" % ZONE)
    ax.bar(n[ok], t_goal[ok] - t_out[ok], bottom=t_out[ok], width=0.7, color=BLUE,
           label="to goal")
    ax.plot(n[~ok], np.zeros((~ok).sum()), "x", color=GREY, ms=8, mew=1.5, clip_on=False,
            label="did not reach")
    ax.set_ylabel("time from the first throttle (s)")
    fig.suptitle("Time to finish the task", x=0.01, ha="left", fontsize=9)
    fig.legend(loc="outside lower center", ncols=4)
    ax.set_ylim(bottom=0)
    episode_axis(ax)
    return fig


def fig_gp(gps):
    """One row per episode number from the first to the last GP; an episode without a GP file stays blank."""
    nums = sorted(gps)
    first = nums[0]
    n_rows = nums[-1] - first + 1
    v_dot = np.full((len(SLICES), n_rows, len(X_GRID)), np.nan)
    w_dot = np.full((len(SLICES), n_rows, len(X_GRID)), np.nan)
    count = np.full((len(SLICES), n_rows, len(X_BINS) - 1), np.nan)
    for num in nums:
        gp = load_gp(gps[num])
        i = num - first
        for j in range(len(SLICES)):
            pitch = np.radians(SLICES[j][1])
            X = np.column_stack([X_GRID, np.full_like(X_GRID, SLICE_V), np.full_like(X_GRID, pitch),
                                 np.zeros_like(X_GRID), np.full_like(X_GRID, SLICE_PWM)])
            y = gp_mean(gp, X)
            v_dot[j, i] = y[:, 0]
            w_dot[j, i] = y[:, 1]
            near = (np.abs(gp["X"][:, 2] - pitch) < np.radians(7.0)) & (np.abs(gp["X"][:, 1] - SLICE_V) < 0.5)
            count[j, i] = np.histogram(gp["X"][near, 0], bins=X_BINS)[0]
    fig, axs = plt.subplots(3, len(SLICES), figsize=(7.2, 7.0), sharex=True, sharey=True, layout="constrained")
    rows = [(v_dot, "speed correction (m/s²)", "RdBu_r"), (w_dot, "pitch-rate correction (rad/s²)", "RdBu_r"),
            (count, "training samples\nwithin 7°, 0.5 m/s", "Greys")]
    for r in range(3):
        field, label, cmap = rows[r]
        norm = Normalize(0.0, max(np.nanmax(field), 1.0))
        if r < 2:
            lim = max(np.nanpercentile(np.abs(field), 99), 1e-6)
            norm = TwoSlopeNorm(0.0, -lim, lim)
        for j in range(len(SLICES)):
            im = axs[r, j].imshow(field[j], extent=[0.0, X_GRID[-1], first - 0.5, nums[-1] + 0.5], origin="lower",
                                  aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
            axs[r, j].spines[["left", "bottom"]].set_visible(False)
        fig.colorbar(im, ax=axs[r, :], label=label, aspect=12)
        axs[r, 0].set_ylabel("episode (its GP file)")
        axs[r, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
    for j in range(len(SLICES)):
        axs[0, j].set_title("%s, pitch %.0f°" % SLICES[j])
        axs[2, j].set_xlabel("x (m)")
    fig.suptitle("What the GP adds to the RLS along x (v %.1f m/s, pitch rate 0, PWM %.0f µs)"
                 % (SLICE_V, SLICE_PWM), x=0.01, ha="left", fontsize=9)
    return fig


def fig_rls(ep, gp_paths):
    d = ep["d"]
    a = rls.nominal_rls_parameters()
    gp_path = gp_for(ep["stamp"], gp_paths)
    sims = [{"label": "two RLS", "color": BLUE, "gp": None}]
    if gp_path is not None:
        sims.append({"label": "two RLS + GP", "color": ORANGE, "gp": load_gp(gp_path)})
    for sim in sims:
        sim["states"], sim["pwm"] = simulate(d, ep["k0"], a, sim["gp"])
    t = d["time"].to_numpy()
    meas = [d["v"].to_numpy(), np.degrees(d["pitch"].to_numpy()), np.degrees(d["pitch_rate"].to_numpy())]
    rows = [("speed (m/s)", 1, 1.0, "m/s"), ("pitch (deg)", 2, np.degrees(1.0), "°"),
            ("pitch rate (deg/s)", 3, np.degrees(1.0), "°/s")]
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 8.0), sharex=True, layout="constrained")
    for i in range(3):
        ylabel, col, scale, unit = rows[i]
        axs[i].plot(t, meas[i], color="black", lw=1.3, label="measured")
        title = "RMS error:"
        for sim in sims:
            y = sim["states"][:, col] * scale
            rms = np.sqrt(np.nanmean((y - meas[i]) ** 2))
            axs[i].plot(t, y, color=sim["color"], lw=1, label=sim["label"])
            title = title + "   %s %.3g %s" % (sim["label"], rms, unit)
        lo = np.nanmin(meas[i])
        hi = np.nanmax(meas[i])
        pad = 0.3 * (hi - lo) + 1e-3
        axs[i].set_ylim(lo - pad, hi + pad)
        axs[i].set_ylabel(ylabel)
        axs[i].set_title(title)
    axs[3].plot(t, d["pwm"].to_numpy(), color="black", lw=1.3)
    for sim in sims:
        axs[3].plot(t, sim["pwm"], color=sim["color"], lw=1)
    axs[3].set_ylabel("PWM (µs)")
    axs[3].set_title("ESC command (the PID copy drives it in the wheelie band)")
    axs[3].set_xlabel("time since the first throttle (s)")
    gp_name = "no GP file"
    if gp_path is not None:
        gp_name = os.path.basename(gp_path)
    fig.suptitle("Whole-signal test of the two RLS: episode %s, %s (y limits: measured range ± 30 %%)"
                 % (ep["stamp"], gp_name), x=0.01, ha="left", fontsize=9)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    return fig


def main():
    folder = LOG_DIR
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    eps = load_block(folder)
    gps = gp_numbers(folder)
    gp_paths = sorted(glob.glob(os.path.join(folder, "gp_*.pt")))
    print_table(eps)
    test = eps[-1]
    if len(sys.argv) > 2:
        for ep in eps:
            if ep["stamp"] == sys.argv[2]:
                test = ep
    figs = {"fig1_learning": fig_learning(eps), "fig2_success": fig_success(eps), "fig3_time": fig_time(eps),
            "fig5_rls_" + test["stamp"]: fig_rls(test, gp_paths)}
    if len(gps) > 0:
        figs["fig4_gp"] = fig_gp(gps)
    if not SAVE:
        plt.show()
        return
    out = os.path.join(folder, "figs")
    os.makedirs(out, exist_ok=True)
    for name in figs:
        path = os.path.join(out, name + ".png")
        figs[name].savefig(path)
        plt.close(figs[name])
        print("saved", path)


if __name__ == "__main__":
    main()