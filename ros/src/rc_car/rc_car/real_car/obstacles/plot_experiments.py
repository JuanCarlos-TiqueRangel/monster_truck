#!/usr/bin/env python3
"""
plot_episodes.py - plots for the MPPI wheelie episode logs.

Reads the episode_YYYYMMDD_HHMMSS.csv files written by the MPPI controller node
(columns t, mcu_time_us, x, v, pitch, pitch_rate, pwm, ref_cmd_deg;
pitch in rad, pitch_rate in rad/s, pwm in us, ref_cmd_deg in deg).

Usage
    1. Set LOG_FOLDER below to the folder with your episode_YYYYMMDD_HHMMSS.csv files.
    2. Run:  python3 plot_episodes.py
    Needs numpy and matplotlib.

Output (in OUT_FOLDER)
    x_vs_pitch_all_runs.<fmt>   x vs pitch, every run on one axis, coloured by outcome
    x_vs_pitch_per_run.<fmt>    x vs pitch, one small panel per run
    x_vs_time_all_runs.<fmt>    x over time for every run, t = 0 at the first throttle
    run_<stamp>.<fmt>           one page per run: x, v, pitch + reference, pitch rate, ESC PWM,
                                x vs pitch, pitch vs pitch rate
    runs_detail.pdf             all run pages in one PDF
    episode_summary.csv         one row per run

Conventions
    pitch < 0 is nose up (the wheelie reference is -62..-55 deg).
    Wheelie mode = ref_cmd_deg < -10 deg (the same test the node uses).
    Flip = the first sample with |pitch| > 90 deg. After a flip the pitch estimate is not
    reliable (near +-180 deg it sweeps through 0 instead of wrapping), so the overview plots
    stop each trace at the flip and the run pages draw the rest in grey.
    Outcome: "Reached B" if x reached B before any flip, "Flipped" if it flipped first,
    otherwise "Stopped before B" (the log ended without either).
    t = 0 is the first sample where the ESC PWM leaves 1500 us (the ESP32 started driving).
"""

import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox


# ============================================================
# SETTINGS - EDIT HERE
# ============================================================

LOG_FOLDER = "logs/exp_gp_obsNF55_A75"              # folder with the episode logs: a path relative to this script, or a full path
FILE_PATTERN = "episode_*.csv"   # file names to look for, e.g. episode_20261217_111254.csv
OUT_FOLDER = "plots"             # figures are saved here (relative to this script, or a full path)
GOAL_X = 3.0                     # x of B in m (ABConfig.goal_x)
FIG_FORMAT = "png"               # "png", "pdf" or "svg"
DPI = 200
MAKE_RUN_PAGES = True            # one detail page per run, plus runs_detail.pdf


# ============================================================
# OTHER SETTINGS
# ============================================================

HERE = Path(__file__).resolve().parent
COLUMNS = ["t", "mcu_time_us", "x", "v", "pitch", "pitch_rate", "pwm", "ref_cmd_deg"]
FLIP_DEG = 90.0                  # |pitch| beyond this = flipped
WHEELIE_REF = (-62.0, -55.0)     # wheelie reference range (deg)
WHEELIE_MODE_BELOW = -10.0       # ref_cmd_deg below this = wheelie mode
NEUTRAL_PWM = 1500.0
PRE_START_S = 1.0                # seconds shown before the first throttle on the run pages

# Colours: fixed categorical order (slot 1, 2, 3), grey ink for text and reference lines
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BAND = "#eeeeee"                 # wheelie reference range
DATA = "#257de0"                 # measured signal on the run pages (slot 1)
REF = "#f47230"                  # pitch reference on the run pages (slot 2)
WASH = "#fde3d6"                 # wheelie mode commanded (slot 2 at 20 %)
WASH_DOT = "#f9c4a9"             # wheelie-mode samples in the x-pitch panel
FADED = "#c2c2c2"                # data after a flip
DASH = (0, (6, 4))
OUTCOMES = {                     # name: (colour, end marker)
    "Reached B": ("#257de0", "o"),
    "Flipped": ("#f47230", "X"),
    "Stopped before B": ("#00b894", "s"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# ============================================================
# DATA
# ============================================================

def read_log(path):
    """Columns of one episode CSV as float arrays; rows that do not parse (a cut last line) are skipped."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        head = next(reader)
        missing = [c for c in COLUMNS if c not in head]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        rows = []
        for r in reader:
            if len(r) != len(head):
                continue
            try:
                rows.append([float(v) for v in r])
            except ValueError:
                continue
    data = np.array(rows, dtype=float).reshape(-1, len(head))
    return {name: data[:, i] for i, name in enumerate(head)}


class Run:

    def __init__(self, path, goal):
        self.path = Path(path)
        m = re.search(r"episode_(\d{8})_(\d{6})", self.path.name)
        if m:
            day, hms = m.groups()
            self.stamp = f"{day}_{hms}"
            self.date = f"{day[:4]}-{day[4:6]}-{day[6:]}"
            self.clock = f"{hms[:2]}:{hms[2:4]}:{hms[4:]}"
        else:
            self.stamp = self.date = self.clock = self.path.stem
        self.num = 0

        d = read_log(path)
        self.t, self.mcu = d["t"], d["mcu_time_us"]
        self.x, self.v = d["x"], d["v"]
        self.pitch = np.degrees(d["pitch"])
        self.rate = np.degrees(d["pitch_rate"])
        self.pwm, self.ref = d["pwm"], d["ref_cmd_deg"]
        self.n = len(self.t)
        self.wheelie = self.ref < WHEELIE_MODE_BELOW

        driving = np.flatnonzero(self.pwm != NEUTRAL_PWM)
        self.t0 = self.t[driving[0]] if len(driving) else self.t[0]
        self.tr = self.t - self.t0                       # time since first throttle

        over = np.flatnonzero(np.abs(self.pitch) > FLIP_DEG)
        self.i_flip = int(over[0]) if len(over) else None
        at_goal = np.flatnonzero(self.x >= goal)
        self.i_goal = int(at_goal[0]) if len(at_goal) else None

        if self.i_flip is not None and (self.i_goal is None or self.i_flip < self.i_goal):
            self.outcome = "Flipped"
        elif self.i_goal is not None:
            self.outcome = "Reached B"
        else:
            self.outcome = "Stopped before B"

        self.ok = np.arange(self.n) <= (self.i_flip if self.i_flip is not None else self.n)

    def until_flip(self, a, b):
        """a and b up to the flip, the last point moved onto the +-90 deg crossing."""
        if self.i_flip is None:
            return a, b
        k = self.i_flip
        if k == 0:
            return a[:1], b[:1]
        p0, p1 = self.pitch[k - 1], self.pitch[k]
        lim = math.copysign(FLIP_DEG, p1)
        f = (lim - p0) / (p1 - p0) if p1 != p0 else 1.0
        return (np.r_[a[:k], a[k - 1] + f * (a[k] - a[k - 1])],
                np.r_[b[:k], b[k - 1] + f * (b[k] - b[k - 1])])

    def summary(self, goal):
        ok = self.ok & (self.tr >= 0)
        dt = np.diff(self.mcu) / 1e3
        note = ""
        if self.outcome == "Flipped" and self.i_goal is not None:
            note = f"crossed B after the flip (pitch {self.pitch[self.i_goal]:.0f} deg at B)"
        return {
            "run": self.num,
            "start": f"{self.date} {self.clock}",
            "outcome": self.outcome,
            "samples": self.n,
            "duration_s": round(self.tr[-1], 2),
            "time_to_B_s": round(self.tr[self.i_goal], 2) if self.outcome == "Reached B" else "",
            "flip_time_s": round(self.tr[self.i_flip], 2) if self.i_flip is not None else "",
            "flip_x_m": round(self.x[self.i_flip], 3) if self.i_flip is not None else "",
            "final_x_m": round(self.x[-1], 3),
            "max_x_m": round(self.x.max(), 3),
            "min_pitch_deg_until_flip": round(self.pitch[self.ok].min(), 1),
            "max_pitch_deg_until_flip": round(self.pitch[self.ok].max(), 1),
            "max_abs_pitch_rate_dps_until_flip": round(np.abs(self.rate[self.ok]).max(), 0),
            "wheelie_mode_time_s": round(np.sum(np.diff(self.t)[ok[:-1] & self.wheelie[:-1]]), 2),
            "median_dt_ms": round(float(np.median(dt)), 1) if len(dt) else "",
            "dropped_samples": int(np.sum(dt > 30.0)) if len(dt) else 0,
            "file": self.path.name,
            "note": note,
        }


def folder(name):
    """A folder setting as a Path: relative names are taken from this script's folder."""
    p = Path(name).expanduser()
    return p if p.is_absolute() else HERE / p


def find_logs(log_dir, pattern):
    """Files in log_dir matching pattern, oldest first (by the date and time in the name)."""
    def key(f):
        m = re.search(r"(\d{8}_\d{6})", f.name)
        return m.group(1) if m else f.name
    return sorted((f for f in log_dir.glob(pattern) if f.is_file()), key=key)


# ============================================================
# PLOT HELPERS
# ============================================================

def pitch_axis(ax, lo=-100, hi=100, step=30, label=True):
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(math.ceil(lo / step) * step, hi + 1e-9, step))
    if label:
        ax.set_ylabel("pitch θ [deg]   (negative = nose up)")


def deg(v):
    """'-62°' with a typographic minus, like the tick labels."""
    return f"{v:.0f}°".replace("-", "\u2212")


LABEL_BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)


def wheelie_band(ax, text=False, x_text=None):
    ax.axhspan(*WHEELIE_REF, color=BAND, lw=0, zorder=0)
    if text:
        ax.text(x_text, WHEELIE_REF[0] - 2, f"wheelie reference {deg(WHEELIE_REF[0])} to {deg(WHEELIE_REF[1])}",
                color=INK2, fontsize=8, ha="right", va="top")


def goal_line(ax, goal, vertical=True, text=True, pos=None):
    """Dashed line at B. pos: axes fraction along the line where the label sits."""
    if vertical:
        ax.axvline(goal, color=INK2, lw=1.1, ls=DASH, zorder=1)
        if text:
            ax.text(goal, 1.0 if pos is None else pos, f"B = {goal:g} m ", color=INK2, fontsize=8,
                    ha="right", va="top", transform=ax.get_xaxis_transform(), bbox=LABEL_BOX, zorder=5)
    else:
        ax.axhline(goal, color=INK2, lw=1.1, ls=DASH, zorder=1)
        if text:
            ax.text(0.003 if pos is None else pos, goal, f"B = {goal:g} m", color=INK2, fontsize=8,
                    ha="left", va="bottom", transform=ax.get_yaxis_transform(), bbox=LABEL_BOX, zorder=5)


def place_labels(ax, items, marker_pts=7, fontsize=7.5):
    """Label points [(x, y, text)] without overlaps: try spots around each point,
    nearest first, and draw a leader line when the label had to move away."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = marker_pts * fig.dpi / 72
    pts = [ax.transData.transform((x, y)) for x, y, _ in items]
    taken = [Bbox.from_bounds(p[0] - px / 2, p[1] - px / 2, px, px) for p in pts]
    frame = ax.get_window_extent(renderer)
    spots = [(6, -5, "left", "top"), (6, 5, "left", "bottom"), (-6, -5, "right", "top"),
             (-6, 5, "right", "bottom"), (0, -9, "center", "top"), (0, 9, "center", "bottom")]
    for r in (18, 30, 44):
        spots += [(r, -r, "left", "top"), (r, r, "left", "bottom"), (-r, -r, "right", "top"),
                  (-r, r, "right", "bottom"), (0, -r, "center", "top"), (0, r, "center", "bottom")]
    for (x, y, s) in items:
        for dx, dy, ha, va in spots:
            far = abs(dx) > 10 or abs(dy) > 10
            t = ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=fontsize, color=INK2, zorder=6, bbox=LABEL_BOX,
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=4) if far else None)
            bb = t.get_window_extent(renderer)
            inside = frame.x0 <= bb.x0 and bb.x1 <= frame.x1 and frame.y0 <= bb.y0 and bb.y1 <= frame.y1
            if inside and not any(bb.overlaps(o) for o in taken):
                taken.append(bb)
                break
            t.remove()


def end_marker(ax, x, y, outcome, size=7):
    color, marker = OUTCOMES[outcome]
    ax.plot([x], [y], ls="none", marker=marker, ms=size, mfc=color, mec="white", mew=1.2, zorder=4)


def outcome_handles(runs):
    handles = []
    for name, (color, marker) in OUTCOMES.items():
        n = sum(r.outcome == name for r in runs)
        if n:
            handles.append(Line2D([], [], color=color, lw=1.6, marker=marker, ms=7, mfc=color,
                                  mec="white", mew=1.2, label=f"{name} ({n})"))
    return handles


def heading(fig, title, subtitle, y=0.975):
    fig.text(0.012, y, title, fontsize=13, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.012, y - 0.042, subtitle, fontsize=9, color=INK2, ha="left", va="top")


def span_list(t, mask):
    """[(start, width)] of the runs of True in mask, each sample lasting until the next one."""
    if not mask.any():
        return []
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    dt_end = np.median(np.diff(t)) if len(t) > 1 else 0.02
    spans = []
    for a, b in zip(edges[::2], edges[1::2]):
        end = t[b] if b < len(t) else t[-1] + dt_end
        spans.append((t[a], end - t[a]))
    return spans


def date_range(runs):
    days = sorted({r.date for r in runs})
    when = days[0] if len(days) == 1 else f"{days[0]} to {days[-1]}"
    return f"{when}, {runs[0].clock} to {runs[-1].clock}"


def order_for_drawing(runs):
    """Flipped first, reached B last (on top)."""
    rank = {"Flipped": 0, "Stopped before B": 1, "Reached B": 2}
    return sorted(runs, key=lambda r: rank[r.outcome])


# ============================================================
# FIGURES
# ============================================================

def fig_x_vs_pitch_all(runs, goal):
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.835, bottom=0.115)

    #wheelie_band(ax, text=True, x_text=goal - 0.03)
    goal_line(ax, goal)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    for r in order_for_drawing(runs):
        xs, ps = r.until_flip(r.x, r.pitch)
        color, _ = OUTCOMES[r.outcome]
        ax.plot(xs, ps, color=color, lw=1.2, alpha=0.9, zorder=2)
        end_marker(ax, xs[-1], ps[-1], r.outcome)

    ax.set_xlim(-0.05, goal + 0.2)
    pitch_axis(ax)
    ax.set_xlabel("x [m]   (A = 0)")
    ax.legend(handles=outcome_handles(runs), loc="lower left", bbox_to_anchor=(0.0, 1.0),
              ncol=3, fontsize=9, handlelength=2.2, columnspacing=1.6, borderaxespad=0.3)
    heading(fig, "x vs pitch, all runs",
            f"{len(runs)} episodes, {date_range(runs)}. Each trace ends at its marker; "
            f"flipped runs stop where |pitch| passed {FLIP_DEG:.0f}°.")
    # fig.text(0.012, 0.018, "After a flip the pitch estimate is not reliable, so it is not drawn. "
    #          "Per-run detail: x_vs_pitch_per_run and the run pages.", fontsize=7.5, color=INK2)
    return fig


def fig_x_vs_pitch_grid(runs, goal):
    n = len(runs)
    ncols = min(5, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.15 * ncols, 2.35 * nrows + 1.25),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.99, top=1 - 1.05 / (2.35 * nrows + 1.25),
                        bottom=0.55 / (2.35 * nrows + 1.25), hspace=0.38, wspace=0.08)
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.axis("off")
            continue
        r = runs[k]
        wheelie_band(ax)
        goal_line(ax, goal, text=False)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        xs, ps = r.until_flip(r.x, r.pitch)
        color, _ = OUTCOMES[r.outcome]
        ax.plot(xs, ps, color=color, lw=1.3, zorder=2)
        end_marker(ax, xs[-1], ps[-1], r.outcome, size=6.5)
        ax.set_title(f"#{r.num}  {r.clock}   {r.outcome}", loc="left", fontsize=9, pad=4)
        ax.set_xlim(-0.05, goal + 0.2)
        pitch_axis(ax, step=45, label=False)
        # columns whose bottom panel is empty: show the x tick labels on the last panel used
        if k + ncols >= n:
            ax.xaxis.set_tick_params(labelbottom=True)
    fig.supxlabel("x [m]", fontsize=9, color=INK2, y=0.012)
    fig.supylabel("pitch θ [deg]   (negative = nose up)", fontsize=9, color=INK2, x=0.008)
    top = 1 - 0.18 / (2.35 * nrows + 1.25)
    fig.text(0.012, top, "x vs pitch, one panel per run", fontsize=13, fontweight="bold", va="top")
    # fig.text(0.012, top - 0.3 / (2.35 * nrows + 1.25),
    #          f"Same axes in every panel. Grey band: wheelie reference {deg(WHEELIE_REF[0])} to "
    #          f"{deg(WHEELIE_REF[1])}. Dashed line: B = {goal:g} m. Flipped runs stop where |pitch| "
    #          f"passed {FLIP_DEG:.0f}°.", fontsize=9, color=INK2, va="top")
    fig.legend(handles=outcome_handles(runs), loc="upper right", ncol=3, fontsize=9,
               bbox_to_anchor=(0.99, top + 0.004), handlelength=2.2)
    return fig


def fig_x_vs_time_all(runs, goal, zoom_s=5.0):
    """Left: the first zoom_s seconds, where the approach and the quick endings happen. Right: whole runs."""
    fig, (az, ax) = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True, gridspec_kw={"width_ratios": (1, 2.3)})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.11, wspace=0.05)
    ends = []
    for r in order_for_drawing(runs):
        ts, xs = r.until_flip(r.tr, r.x)
        keep = ts >= -0.5
        color, _ = OUTCOMES[r.outcome]
        for a in (az, ax):
            a.plot(ts[keep], xs[keep], color=color, lw=1.3, alpha=0.95, zorder=2)
            end_marker(a, ts[-1], xs[-1], r.outcome)
        ends.append((ts[-1], xs[-1], f"#{r.num}"))
    t_max = max(e[0] for e in ends)
    for a, (lo, hi) in ((az, (-0.5, zoom_s)), (ax, (-0.5, t_max + 0.04 * (t_max + 0.5)))):
        a.set_xlim(lo, hi)
        a.set_ylim(-0.1, goal + 0.4)
        a.set_xlabel("time since first throttle [s]")
    goal_line(az, goal, vertical=False, pos=0.02)
    goal_line(ax, goal, vertical=False, pos=0.35)
    az.set_ylabel("x [m]")
    az.set_title(f"first {zoom_s:g} s", loc="left", fontsize=10)
    ax.set_title("whole runs", loc="left", fontsize=10)
    place_labels(az, sorted([e for e in ends if e[0] <= zoom_s], key=lambda e: -e[1]))
    place_labels(ax, sorted([e for e in ends if e[0] > zoom_s], key=lambda e: -e[1]))
    fig.legend(handles=outcome_handles(runs), loc="lower left", bbox_to_anchor=(0.055, 0.845),
               ncol=3, fontsize=9, handlelength=2.2, columnspacing=1.6)
    heading(fig, "Position over time, all runs",
            f"t = 0 at the first non-neutral ESC PWM. Labels are run numbers (as in x_vs_pitch_per_run); "
            f"runs that end in the first {zoom_s:g} s are labelled on the left. Flipped runs stop at the flip.")
    return fig


def fig_run(r, goal):
    fig = plt.figure(figsize=(13, 8.8))
    gl = fig.add_gridspec(5, 1, left=0.07, right=0.60, top=0.855, bottom=0.07, hspace=0.16)
    gr = fig.add_gridspec(2, 1, left=0.67, right=0.985, top=0.815, bottom=0.07, hspace=0.36,
                          height_ratios=(3, 2))
    axs = []
    for i in range(5):
        axs.append(fig.add_subplot(gl[i, 0], sharex=axs[0] if axs else None))
    axp = fig.add_subplot(gr[0, 0])
    axh = fig.add_subplot(gr[1, 0])

    show = r.tr >= -PRE_START_S
    idx = np.arange(r.n)
    k = r.i_flip
    pre = show & (idx <= k) if k is not None else show
    post = show & (idx >= k) if k is not None else np.zeros(r.n, bool)
    flipped = k is not None
    if not pre.any():                      # flipped before the shown window: nothing to draw in blue
        pre = show

    # pitch limits shared by the pitch panel and the x-pitch panel (grey post-flip data included)
    vis = show if flipped else pre
    plo = max(-190.0, min(-70.0, r.pitch[vis].min() - 8))
    phi = min(190.0, max(20.0, r.pitch[vis].max() + 8))
    pstep = 90 if phi - plo > 200 else 30

    series = [(r.x, "x [m]"), (r.v, "v [m/s]"), (r.pitch, "pitch θ [deg]"),
              (r.rate, "pitch rate\n[deg/s]"), (r.pwm, "ESC PWM [µs]")]
    spans = span_list(r.tr[show], r.wheelie[show])
    for i, (ax, (y, label)) in enumerate(zip(axs, series)):
        if spans:
            ax.broken_barh(spans, (0, 1), facecolors=WASH, lw=0, zorder=0,
                           transform=ax.get_xaxis_transform())
        ax.plot(r.tr[pre], y[pre], color=DATA, lw=1.1, zorder=3)
        if post.any():
            ax.plot(r.tr[post], y[post], color=FADED, lw=1.0, zorder=2)
        if flipped:
            ax.axvline(r.tr[k], color=INK2, lw=0.9, ls=DASH, zorder=1)
        ax.set_ylabel(label)
        ax.yaxis.set_label_coords(-0.075, 0.5)
        if i < 4:
            ax.tick_params(labelbottom=False)

    ax_x, ax_v, ax_p, ax_r, ax_w = axs
    goal_line(ax_x, goal, vertical=False)
    ax_x.set_ylim(min(-0.1, r.x[show].min() - 0.1), max(goal + 0.35, r.x[show].max() + 0.1))
    if flipped:
        ax_x.text(r.tr[k], 1.0, " flip", color=INK2, fontsize=8, ha="left", va="top",
                  transform=ax_x.get_xaxis_transform())
    ax_v.axhline(0, color=AXIS, lw=0.8, zorder=1)
    refline = np.where(r.wheelie, r.ref, np.nan)
    ax_p.plot(r.tr[show], refline[show], color=REF, lw=1.1, drawstyle="steps-post", zorder=2)
    ax_p.axhline(0, color=AXIS, lw=0.8, zorder=1)
    pitch_axis(ax_p, plo, phi, pstep, label=False)
    ax_r.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax_w.axhline(NEUTRAL_PWM, color=INK2, lw=0.9, ls=DASH, zorder=1)
    ax_w.text(0.997, NEUTRAL_PWM, f"neutral {NEUTRAL_PWM:.0f}", color=INK2, fontsize=7.5, ha="right",
              va="bottom", transform=ax_w.get_yaxis_transform(), bbox=LABEL_BOX, zorder=5)
    ax_w.set_xlabel("time since first throttle [s]")
    ax_w.set_xlim(r.tr[show][0], r.tr[-1] + 0.01 * (r.tr[-1] - r.tr[show][0]))

    # x vs pitch
    wheelie_band(axp)
    goal_line(axp, goal)
    axp.axhline(0, color=AXIS, lw=0.8, zorder=1)
    wm = show & r.wheelie
    axp.plot(r.x[wm], r.pitch[wm], ls="none", marker="o", ms=5, mfc=WASH_DOT, mec="none", zorder=1.5)
    axp.plot(r.x[pre], r.pitch[pre], color=DATA, lw=1.1, zorder=3)
    if post.any():
        axp.plot(r.x[post], r.pitch[post], color=FADED, lw=1.0, zorder=2)
    axp.set_xlim(-0.05, goal + 0.2)
    pitch_axis(axp, plo, phi, pstep, label=False)
    axp.set_xlabel("x [m]")
    axp.set_ylabel("pitch θ [deg]")
    axp.set_title("x vs pitch", loc="left", fontsize=10)

    # pitch vs pitch rate
    axh.axhline(0, color=AXIS, lw=0.8, zorder=1)
    axh.axvline(0, color=AXIS, lw=0.8, zorder=1)
    axh.plot(r.pitch[pre], r.rate[pre], color=DATA, lw=0.9, zorder=3)
    if post.any():
        axh.plot(r.pitch[post], r.rate[post], color=FADED, lw=0.8, zorder=2)
    pp, rr = r.pitch[pre], r.rate[pre]
    padp = max(5.0, 0.06 * np.ptp(pp))
    padr = max(20.0, 0.06 * np.ptp(rr))
    axh.set_xlim(pp.min() - padp, pp.max() + padp)
    axh.set_ylim(rr.min() - padr, rr.max() + padr)
    axh.set_xlabel("pitch θ [deg]")
    axh.set_ylabel("pitch rate [deg/s]")
    axh.set_title("pitch vs pitch rate" + (" (before the flip)" if flipped else ""), loc="left", fontsize=10)

    # heading
    if r.outcome == "Reached B":
        what = f"Reached B (x = {goal:g} m) {r.tr[r.i_goal]:.1f} s after the first throttle."
    elif r.outcome == "Flipped":
        what = (f"Flipped (|pitch| passed {FLIP_DEG:.0f}°) at x = {r.x[k]:.2f} m, "
                f"{r.tr[k]:.1f} s after the first throttle.")
        if r.i_goal is not None:
            what += f" Crossed B afterwards, at pitch {deg(r.pitch[r.i_goal])}."
    else:
        what = f"Log ended at x = {r.x[-1]:.2f} m without reaching B and without flipping."
    idle = r.tr[show][0] - r.tr[0]
    heading(fig, f"Run #{r.num}   {r.date} {r.clock}   {r.outcome}",
            what + f"  t = 0 at the first non-neutral ESC PWM ({idle:.1f} s of idle before it not shown).",
            y=0.975)

    handles = [Line2D([], [], color=DATA, lw=1.6, label="measured"),
               Line2D([], [], color=REF, lw=1.6, label="pitch reference (wheelie mode)"),
               Patch(facecolor=WASH, edgecolor="none", label="wheelie mode commanded")]
    if flipped:
        handles.append(Line2D([], [], color=FADED, lw=1.6, label="after the flip (pitch estimate unreliable)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.905), ncol=len(handles),
               fontsize=8.5, handlelength=2.0, columnspacing=1.8)
    return fig


# ============================================================
# MAIN
# ============================================================

def main():
    log_dir, out = folder(LOG_FOLDER), folder(OUT_FOLDER)
    goal = GOAL_X
    if not log_dir.is_dir():
        sys.exit(f"LOG_FOLDER not found: {log_dir}")
    files = find_logs(log_dir, FILE_PATTERN)
    if not files:
        sys.exit(f"no files matching {FILE_PATTERN} in {log_dir}")

    runs = []
    for f in files:
        try:
            r = Run(f, goal)
        except Exception as e:
            print(f"skipped {f.name}: {e}", file=sys.stderr)
            continue
        if r.n < 2:
            print(f"skipped {f.name}: fewer than 2 samples", file=sys.stderr)
            continue
        runs.append(r)
    if not runs:
        sys.exit("no usable episode logs")
    for i, r in enumerate(runs, 1):
        r.num = i

    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(runs)} runs from {log_dir}, B = {goal:g} m -> {out}")

    def save(fig, name, dpi=DPI):
        fig.savefig(out / f"{name}.{FIG_FORMAT}", dpi=dpi)
        plt.close(fig)

    save(fig_x_vs_pitch_all(runs, goal), "x_vs_pitch_all_runs")
    save(fig_x_vs_pitch_grid(runs, goal), "x_vs_pitch_per_run")
    save(fig_x_vs_time_all(runs, goal), "x_vs_time_all_runs")

    if MAKE_RUN_PAGES:
        with PdfPages(out / "runs_detail.pdf") as pdf:
            for r in runs:
                fig = fig_run(r, goal)
                pdf.savefig(fig)
                fig.savefig(out / f"run_{r.stamp}.{FIG_FORMAT}", dpi=min(DPI, 160))
                plt.close(fig)

    rows = [r.summary(goal) for r in runs]
    with open(out / "episode_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'#':>3} {'start':>8}  {'outcome':<17} {'dur s':>6} {'final x':>8} {'min pitch':>9}  note")
    for s, r in zip(rows, runs):
        print(f"{s['run']:>3} {r.clock:>8}  {s['outcome']:<17} {s['duration_s']:>6} {s['final_x_m']:>8} "
              f"{s['min_pitch_deg_until_flip']:>9}  {s['note']}")


if __name__ == "__main__":
    main()