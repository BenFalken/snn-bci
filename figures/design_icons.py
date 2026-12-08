"""
Small explanatory pictures for the design figures (fig_lsnn_design.py, fig_speck_design.py), drawn in mm on an axes
whose y points down. Each takes (ax, x, y, w, h) = the box it fills.
"""
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle

import style

INK, MUTED = style.INK, style.MUTED
FAINT = "#9a9ea8"
LSNN = style.COLOR["lsnn"]
LSNN_L = "#f6c9ab"
LSNN_D = "#b84a00"
PLAIN = "#8a8f9c"
HOST = "#2a7f62"


def t(ax, x, y, s, size=4.6, color=MUTED, ha="left", va="top", weight="normal", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=9, linespacing=1.2, **kw)


def badge(ax, x, y, n):
    """A numbered marker: light grey disc, the number inside."""
    ax.add_patch(Circle((x, y), 0.95, fc="#e3e6ec", ec="none", zorder=9))
    ax.text(x, y + 0.05, str(n), fontsize=4.6, fontweight="bold", color=INK, ha="center", va="center", zorder=10)


def numbered_notes(ax, items, y, size=5.1):
    """Notes after numbered markers, one per (x, text), side by side under the part of the drawing they describe."""
    rend, inv, end = ax.figure.canvas.get_renderer(), ax.transData.inverted(), -1e9
    for k, (x, s) in enumerate(items):
        x = max(x, end + 1.6)                          # never run into the previous note
        badge(ax, x + 1.0, y, k + 1)
        tx = ax.text(x + 2.5, y, s, fontsize=size, color=INK, ha="left", va="center", zorder=9)
        end = inv.transform(tx.get_window_extent(rend).get_points())[1, 0]


def fitted_label(ax, x, yc, s, h, size=4.6):
    """A rotated (vertical) axis label centred at (x, yc), right-aligned to x, its length capped at h (mm): the font
    shrinks until it fits."""
    tx = ax.text(x, yc, s, fontsize=size, color=INK, rotation=90, ha="right", va="center", zorder=6,
                 linespacing=1.0)
    r = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    for _ in range(12):
        bb = tx.get_window_extent(r)
        (_, y0), (_, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        if abs(y1 - y0) <= h:
            break
        size *= 0.94
        tx.set_fontsize(size)
    return tx


def arr(ax, p0, p1, color=FAINT, lw=0.6, rad=0.0, head=2.6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head * 0.4},head_width={head * 0.25}",
                                 connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, zorder=7, shrinkA=0,
                                 shrinkB=0))


def loop_arrow(ax, cx, cy, r=1.6, color=LSNN, lw=0.9):
    """A clear circular arrow (recurrence), centred at (cx, cy)."""
    ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=200, theta2=520 - 40, color=color, lw=lw, zorder=8))
    a = np.deg2rad(480)
    x0, y0 = cx + r * np.cos(a), cy - r * np.sin(a)
    ax.add_patch(FancyArrowPatch((x0 - 0.05, y0 - 0.6), (x0 + 0.35, y0 + 0.35),
                                 arrowstyle="-|>,head_length=1.0,head_width=0.7", color=color, lw=lw, zorder=8))


# ---------------------------------------------------------------- the LSNN's core
def recurrent_ring(ax, x, y, w, h, n=8, frac=0.9, seed=0):
    """A recurrent layer: neurons on a ring, each feeding several others (chords); adaptive ones filled orange."""
    cx, cy, r = x + w / 2, y + h / 2, min(w, h) / 2 - 1.2
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
    pts = [(cx + r * np.cos(a), cy - r * np.sin(a)) for a in ang]
    rng = np.random.default_rng(seed)
    for i in range(n):
        for j in rng.choice([k for k in range(n) if k != i], 2, replace=False):
            arr(ax, pts[i], pts[j], color="#e8b394", lw=0.45, rad=0.15, head=1.6)
    for i, p in enumerate(pts):
        adaptive = i != n - 1 if frac > 0 else False
        ax.add_patch(Circle(p, 0.9, fc=LSNN if adaptive else "white", ec=LSNN if adaptive else PLAIN, lw=0.7,
                            zorder=8))


def alif_grid(ax, x, y, w, h, n=10, frac=0.9, seed=1):
    """n x n neurons: frac adaptive (orange), the rest with a fixed threshold (grey outline)."""
    rng = np.random.default_rng(seed)
    plain = set(rng.choice(n * n, int(round(n * n * (1 - frac))), replace=False))
    d = min(w, h) / n
    for k in range(n * n):
        i, j = divmod(k, n)
        ax.add_patch(Circle((x + (j + 0.5) * d, y + (i + 0.5) * d), d * 0.36,
                            fc="white" if k in plain else LSNN, ec=PLAIN if k in plain else LSNN, lw=0.5, zorder=8))


def threshold_trace(ax, x, y, w, h, label=False):
    """Spikes (ticks) and two thresholds: fixed (grey dashed) and adaptive (orange: rises at each spike, relaxes)."""
    T = 200
    spikes = [30, 40, 48, 55, 120, 128]
    th = np.ones(T)
    b = 0.0
    for k in range(T):
        b *= np.exp(-1 / 45)
        if k in spikes:
            b += 0.35
        th[k] = 1 + b
    X = lambda k: x + w * k / T
    Y = lambda v: y + h - (v - 0.6) / 1.8 * h
    ax.plot([X(0), X(T)], [Y(1), Y(1)], color=PLAIN, lw=0.6, ls=(0, (2, 1.4)), zorder=8)
    ax.plot([X(k) for k in range(T)], [Y(v) for v in th], color=LSNN, lw=0.9, zorder=8)
    for s in spikes:
        ax.plot([X(s)] * 2, [y + h, y + h - 1.2], color=INK, lw=0.6, zorder=8)
    if label:                                          # what is drawn: the spike threshold, raised by each spike
        t(ax, X(T) + 0.6, Y(1), "resting\nthreshold", size=3.9, color=PLAIN, ha="left", va="center")   # clear of the spikes
        k = int(np.argmax(th))
        t(ax, X(T), Y(th[spikes[-1]]) - 1.6, "decays over 500 ms", size=3.9, color=LSNN_D, ha="right", va="bottom")
        t(ax, X(-4), y + h - 0.6, "output spikes\ndrive up threshold", size=3.9, color=INK, ha="right", va="center")


def filter_traces(ax, x, y, w, h, taus=(260.0, 30.0, 4.0), labels=("1.3 s", "150 ms", "20 ms")):
    """Synaptic filters, drawn like the threshold: one input spike train (ticks, bottom) and the current it releases
    into neurons with a long (1.3 s), middle (150 ms) and short (20 ms) filter, one row each (5 ms per sample). Each
    row is scaled to its own height (unit gain: all carry the same mean)."""
    T = 200
    spikes = [4, 8, 12, 16, 20, 40, 52, 56, 60]
    X = lambda k: x + w * k / T
    n, top0, bot0 = len(taus), y - 0.3, y + h - 4.3
    rh = (bot0 - top0) / n
    cols = (LSNN_D, LSNN, "#f0a071")
    for r, (tau, lab) in enumerate(zip(taus, labels)):
        top, base = top0 + r * rh + 0.35, top0 + (r + 1) * rh
        a, i, tr = np.exp(-1 / tau), 0.0, np.zeros(T)
        for k in range(T):
            i = a * i + (1 - a) * (k in spikes)
            tr[k] = i
        tr = tr / tr.max()
        ax.plot([X(0), X(T)], [base, base], color=FAINT, lw=0.4, zorder=7)
        ax.plot([X(k) for k in range(T)], base - (base - top) * tr, color=cols[r], lw=0.9, zorder=8)
        t(ax, X(0) - 0.6, (top + base) / 2, lab, size=3.9, color=LSNN_D, ha="right", va="center")   # left of its row
    for s_ in spikes:
        ax.plot([X(s_)] * 2, [y + h, y + h - 1.2], color=INK, lw=0.6, zorder=8)
    t(ax, X(T), y + h + 0.1, "input spikes release\ncurrent over time", size=3.9, color=INK, ha="right", va="bottom")


def filter_kernels(ax, x, y, w, h, taus=(0.02, 0.1, 0.4, 1.3)):
    """Synaptic filters: the response to one input spike, for time constants 20 ms to 1.3 s (unit gain)."""
    tt = np.linspace(0, 1.5, 120)
    for k, tau in enumerate(taus):
        v = np.exp(-tt / tau)
        ax.plot(x + w * tt / 1.5, y + h - h * 0.92 * v, color=LSNN, lw=0.8, alpha=0.35 + 0.65 * k / (len(taus) - 1),
                zorder=8)
    ax.plot([x, x + w], [y + h, y + h], color=FAINT, lw=0.5, zorder=7)


# ---------------------------------------------------------------- readouts
def smooth_cascade(ax, x, y, w, h, stages=2, color=LSNN, out="velocity", trace=True):
    """Spikes -> leaky stage(s) -> a smooth output trace."""
    rng = np.random.default_rng(4)
    ys = y + h * 0.5
    for s in np.flatnonzero(rng.random(18) < 0.45):
        ax.plot([x + s * 0.5] * 2, [ys - 1.2, ys + 1.2], color=INK, lw=0.5, zorder=8)
    xx = x + 10.5
    arr(ax, (x + 9.0, ys), (xx, ys))
    for k in range(stages):
        tt = np.linspace(0, 1, 30)
        ax.add_patch(Rectangle((xx, ys - 2.4), 5.5, 4.8, fc="white", ec=color, lw=0.6, zorder=8))
        ax.plot(xx + 0.6 + 4.3 * tt, ys + 1.8 - 3.6 * np.exp(-tt * 3), color=color, lw=0.7, zorder=9)
        xx += 5.5
        arr(ax, (xx, ys), (xx + 1.6, ys))
        xx += 1.6
    if not trace:
        return xx
    tt = np.linspace(0, 1, 60)
    v = 0.6 * np.sin(2 * np.pi * 1.2 * tt) + 0.3 * np.sin(2 * np.pi * 2.6 * tt + 1)
    ax.plot(xx + 0.4 + (w - (xx - x) - 0.8) * tt, ys - 1.9 * v, color=INK, lw=0.9, zorder=8)
    if out:
        t(ax, xx + 0.4, ys + 2.6, out, size=4.4)
    return xx


def spectrogram(ax, x, y, w, h, seed=2, cmap_color=(0.0, 0.45, 0.70)):
    rng = np.random.default_rng(seed)
    nb, nt = 12, 18
    base = np.convolve(rng.random(nt), np.ones(3) / 3, mode="same")
    for j in range(nt):
        for i in range(nb):
            v = np.clip(base[j] * np.exp(-((i - 3 - 4 * base[j]) ** 2) / 8) + 0.1 * rng.random(), 0, 1)
            ax.add_patch(Rectangle((x + j * w / nt, y + h - (i + 1) * h / nb), w / nt, h / nb,
                                   fc=(*cmap_color, 0.12 + 0.85 * v), ec="none", zorder=8))


def phoneme_scores(ax, x, y, w, h, color=LSNN, seq="M · AY · T R EH", seed=3):
    rng = np.random.default_rng(seed)
    n, m = 7, 14
    hot = rng.integers(0, n, m)
    for j in range(m):
        for i in range(n):
            ax.add_patch(Rectangle((x + j * w / m, y + i * (h - 2.6) / n), w / m * 0.9, (h - 2.6) / n * 0.85,
                                   fc=color if i == hot[j] and j % 3 != 1 else "#eef0f3", ec="none", zorder=8))
    t(ax, x, y + h - 2.0, seq, size=4.3, color=INK, family="monospace")


def population(ax, x, y, w, h, color=style.COLOR["speck"]):
    """Two rows of 18 output neurons (one row per axis), each with a preferred velocity; firing (fill) weights them;
    the velocity is their rate-weighted mean (arrow)."""
    rng = np.random.default_rng(6)
    for r, (lab, peak) in enumerate((("x", 0.65), ("y", 0.3))):
        yy = y + 1.5 + r * h / 2
        rates = np.exp(-((np.linspace(0, 1, 18) - peak) ** 2) / 0.02) * (0.7 + 0.3 * rng.random(18))
        for k, v in enumerate(rates):
            ax.add_patch(Circle((x + 3 + k * (w - 6) / 17, yy), 0.62, fc=color, ec=color, lw=0.4, alpha=0.1 + 0.9 * v,
                                zorder=8))
        px = x + 3 + peak * (w - 6)
        ax.plot([px, px], [yy - 1.4, yy + 1.4], color=INK, lw=0.8, zorder=9)
        t(ax, x, yy, lab, size=4.4, color=INK, va="center")


# ---------------------------------------------------------------- training
def loso(ax, x, y, w, h, color=LSNN, labels=True):
    """Pre-train on all other sessions, then fine-tune on the session itself."""
    bw, gap = 2.4, 0.6
    for k in range(6):
        ax.add_patch(Rectangle((x + k * (bw + gap), y + 1.0), bw, 4.0, fc="#d9dbe1" if k != 3 else "white",
                               ec=FAINT if k != 3 else color, lw=0.6, ls="-" if k != 3 else (0, (1.5, 1)), zorder=8))
    xx = x + 6 * (bw + gap) + 0.4
    if not labels:                                     # one arrow from the other sessions to this one
        arr(ax, (xx, y + 3), (xx + 16.2, y + 3))
    else:
        arr(ax, (xx, y + 3), (xx + 3, y + 3))
    if labels:
        t(ax, xx + 3.4, y + 1.0, "pre-train", size=4.4, color=INK, weight="bold")
    if labels:
        arr(ax, (xx + 13.2, y + 3), (xx + 16.2, y + 3))
    ax.add_patch(Rectangle((xx + 16.6, y + 1.0), bw, 4.0, fc=LSNN_L, ec=color, lw=0.7, zorder=8))
    if labels:
        t(ax, xx + 19.8, y + 1.0, "fine-tune on\nthis session", size=4.4, color=INK, weight="bold")
    return xx


def noise_dropout(ax, x, y, w, h):
    """Training noise: the input with white noise and a constant offset; dropout: some units silenced each step."""
    tt = np.linspace(0, 1, 50)
    v = 0.5 * np.sin(2 * np.pi * 1.5 * tt)
    rng = np.random.default_rng(3)
    ax.plot(x + 11 * tt, y + 3.2 - 1.6 * v, color=FAINT, lw=0.8, zorder=8)
    ax.plot(x + 11 * tt, y + 2.4 - 1.6 * (v + 0.25 * rng.standard_normal(50)), color=LSNN, lw=0.6, zorder=8)
    gx = x + 15
    for k in range(12):
        i, j = divmod(k, 4)
        dead = k in (1, 6, 11)
        ax.add_patch(Circle((gx + j * 2.0, y + 1.4 + i * 1.7), 0.6, fc="white" if dead else LSNN,
                            ec=FAINT if dead else LSNN, lw=0.5, zorder=8))
        if dead:
            ax.plot([gx + j * 2.0 - 0.6, gx + j * 2.0 + 0.6], [y + 0.8 + i * 1.7, y + 2.0 + i * 1.7], color=INK,
                    lw=0.5, zorder=9)


def day_gains(ax, x, y, w, h, days=8, color=LSNN):
    """A learned gain per channel and day (bars), in front of one shared network."""
    rng = np.random.default_rng(7)
    for d in range(days):
        xx = x + d * 2.4
        for c in range(4):
            g = 0.5 + rng.random()
            ax.add_patch(Rectangle((xx + c * 0.5, y + 4.6 - 2.2 * g), 0.4, 2.2 * g, fc=color, ec="none",
                                   alpha=0.45 + 0.4 * (c % 2), zorder=8))
    arr(ax, (x + days * 2.4 + 0.3, y + 3.0), (x + days * 2.4 + 3.0, y + 3.0))
    ax.add_patch(Rectangle((x + days * 2.4 + 3.3, y + 1.2), 3.6, 3.6, fc=LSNN_L, ec=color, lw=0.6, zorder=8))
    t(ax, x + days * 2.4 + 7.6, y + 1.3, "one shared\nnetwork", size=4.3, color=INK)


def dial(ax, x, y, r=2.0, color="#6a5acd"):
    """A dial (a tuned setting), centred at (x, y)."""
    ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=0.8, zorder=8))
    for a in np.linspace(np.pi * 1.15, -np.pi * 0.15, 6):
        ax.plot([x + r * np.cos(a), x + 1.25 * r * np.cos(a)], [y - r * np.sin(a), y - 1.25 * r * np.sin(a)],
                color=color, lw=0.45, zorder=8)
    ax.plot([x, x + 0.8 * r * np.cos(np.pi * 0.35)], [y, y - 0.8 * r * np.sin(np.pi * 0.35)], color=color, lw=1.0,
            zorder=9)


def weights(ax, x, y, w, h, color=HOST, seed=0):
    rng = np.random.default_rng(seed)
    n, m = 6, 5
    for i in range(n):
        for j in range(m):
            ax.add_patch(Rectangle((x + j * w / m, y + i * h / n), w / m * 0.86, h / n * 0.8, fc=color, ec="none",
                                   alpha=0.25 + 0.7 * rng.random(), zorder=8))


def traces(ax, x, y, w, h, color=MUTED):
    """Spikes -> leaky traces at several time constants (host memory)."""
    rng = np.random.default_rng(9)
    for s in np.flatnonzero(rng.random(12) < 0.5):
        ax.plot([x + s * 0.5] * 2, [y + h / 2 - 1.2, y + h / 2 + 1.2], color=INK, lw=0.5, zorder=8)
    xx = x + 6.5
    arr(ax, (x + 6.0, y + h / 2), (xx + 1.2, y + h / 2))
    tt = np.linspace(0, 1, 30)
    for k, tau in enumerate((0.08, 0.25, 0.7)):
        ax.plot(xx + 1.6 + 6 * tt, y + h / 2 + 2.0 - 3.6 * np.exp(-tt / tau), color=color, lw=0.7,
                alpha=0.4 + 0.3 * k, zorder=8)
    return xx + 8.2


def self_loop(ax, cx, top, color=LSNN, lw=0.9, width=1.2, height=2.6, head=1.0):
    """Recurrence as a self-loop: an arrow that leaves the top of a layer (drawn as a column whose top edge is at
    y = top, in an axis whose y grows downwards) and curves back into it, its head pointing down into the layer."""
    from matplotlib.path import Path
    p = Path([(cx + width / 2, top), (cx + width * 1.6, top - height), (cx - width * 1.6, top - height),
              (cx - width / 2, top)], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    ax.add_patch(FancyArrowPatch(path=p, arrowstyle=f"-|>,head_length={head},head_width={head * 0.7}", color=color,
                                 lw=lw, zorder=8, shrinkA=0, shrinkB=0))


def read_arrow(ax, p0, p1, color=FAINT, lw=0.6, rad=0.0, head=0.8):
    """A readout arrow from a layer to the readout node."""
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head},head_width={head * 0.6}",
                                 connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, zorder=6, shrinkA=0,
                                 shrinkB=0))


# ---------------------------------------------------------------- 2026-11-30 redesign
def unrolled_recurrence(ax, x, y, w, h, color=LSNN):
    """Recurrence unrolled in time: two layers (rows) at three steps (columns). Input enters layer 1 each step, layer 1
    feeds layer 2, and each layer's spikes feed back into the same layer at the next step (orange arrows)."""
    steps, labs = 3, ("t − 1", "t", "t + 1")
    bw, bh = 3.2, 2.4
    xs = [x + 4.0 + k * (w - 6.5) / (steps - 1) for k in range(steps)]
    ys = {2: y + 1.0, 1: y + 1.0 + (h - 6.0) / 2 + 0.4}             # layer 2 above layer 1
    yin = y + h - 2.6
    for k, cx in enumerate(xs):
        for L, yy in ys.items():
            ax.add_patch(Rectangle((cx - bw / 2, yy), bw, bh, fc=color, ec=color, lw=0.5, zorder=8))
        arr(ax, (cx, yin), (cx, ys[1] + bh + 0.15), color=FAINT, lw=0.5, head=1.6)      # input -> layer 1
        arr(ax, (cx, ys[1] - 0.05), (cx, ys[2] + bh + 0.15), color=FAINT, lw=0.5, head=1.6)  # layer 1 -> layer 2
        t(ax, cx, yin + 0.3, labs[k], size=4.2, color=MUTED, ha="center")
        if k:
            for yy in ys.values():                                    # recurrence: previous step -> this step
                arr(ax, (xs[k - 1] + bw / 2 + 0.1, yy + bh / 2), (cx - bw / 2 - 0.15, yy + bh / 2), color=color,
                    lw=0.8, head=1.8)
    t(ax, x, ys[2] + bh / 2, "L2", size=4.4, color=INK, va="center")
    t(ax, x, ys[1] + bh / 2, "L1", size=4.4, color=INK, va="center")


def channel_input(ax, x, y, w, h, kind="binary", rows=8, cols=34, seed=0):
    """A few input channels over time: spikes as ticks ('binary': dense, 'sparse'), or graded features as shades
    ('graded')."""
    rng = np.random.default_rng(seed)
    dy = h / rows
    if kind == "graded":
        dx = w / (cols // 2)
        v = np.clip(rng.normal(0.4, 0.25, (rows, cols // 2)), 0, 1)
        for i in range(rows):
            for j in range(cols // 2):
                ax.add_patch(Rectangle((x + j * dx, y + i * dy), dx * 0.92, dy * 0.85, fc=INK, ec="none",
                                       alpha=0.08 + 0.75 * v[i, j], zorder=8))
        return
    p = 0.22 if kind == "binary" else 0.12
    dx = w / cols
    for i in range(rows):
        ax.plot([x, x + w], [y + (i + 0.5) * dy] * 2, color="#eceef2", lw=0.4, zorder=7)
        for j in np.flatnonzero(rng.random(cols) < p):
            ax.plot([x + (j + 0.5) * dx] * 2, [y + i * dy + 0.15, y + (i + 1) * dy - 0.15], color=INK, lw=0.55,
                    zorder=8)


def trace_readout(ax, x, y, w, h, stages=1, color=LSNN, n=3, seed=4):
    """Each neuron's spikes (ticks) and the leaky trace they leave (rises at a spike, decays after); returns the right
    edge. With two stages the trace is smoothed twice."""
    rng = np.random.default_rng(seed)
    T = 120
    dy = h / n
    for i in range(n):
        s = np.zeros(T)
        s[rng.choice(T, 7, replace=False)] = 1
        tr = np.zeros(T)
        for _ in range(stages):
            v, acc = np.zeros(T), 0.0
            for k in range(T):
                acc = acc * np.exp(-1 / 10) + (s[k] if _ == 0 else tr[k] * 0.12)
                v[k] = acc
            tr = v
        tr = tr / max(tr.max(), 1e-9)
        base = y + (i + 1) * dy - 0.3
        X = lambda k: x + w * k / T
        for k in np.flatnonzero(s):
            ax.plot([X(k)] * 2, [base, base - 0.9], color=INK, lw=0.5, zorder=8)
        ax.plot([X(k) for k in range(T)], base - (dy - 0.8) * tr, color=color, lw=0.7, zorder=9)
    return x + w


def recurrence_steps(ax, x, y, w, h, color=LSNN, n=8, steps=("t − 1", "t", "t + 1"), seed=3):
    """One recurrent layer unrolled over three steps, time running left to right: each step is a column of neurons
    (filled = spiked) that takes that step's input (thin grey arrow, below). One example neuron per step shows the
    recurrence: its spike reaches every neuron of the layer at the next step (curved orange lines)."""
    from matplotlib.path import Path
    rng = np.random.default_rng(seed)
    k = len(steps)
    top, bot = y + 1.6, y + h - 3.0                       # column extent (y grows downward)
    ys = [top + j * (bot - top) / (n - 1) for j in range(n)]
    r = min(0.5, (bot - top) / (n - 1) * 0.40)
    x0, x1 = x + 3.0, x + w - 3.0
    xs = [x0 + i * (x1 - x0) / (k - 1) for i in range(k)]
    fired = [set(rng.choice(n, 3, replace=False).tolist()) for _ in steps]
    src = [2, 5]                                          # the example neuron of each step that feeds the next one
    for i in range(k - 1):
        fired[i].add(src[i])
    for i, xx in enumerate(xs):
        for j, yy in enumerate(ys):
            ex = i < k - 1 and j == src[i]
            ax.add_patch(Circle((xx, yy), r, fc=color if j in fired[i] else "white",
                                ec=LSNN_D if ex else color, lw=0.9 if ex else 0.5, zorder=8))
        t(ax, xx, top - r - 0.5, steps[i], size=4.4, color=INK, ha="center", va="bottom")
        arr(ax, (xx, y + h - 0.2), (xx, bot + r + 0.25), color=FAINT, lw=0.45, head=1.2)   # this step's input
        if i + 1 < k:                                     # example neuron -> every neuron of the next step
            xa, ya, xb = xx + r, ys[src[i]], xs[i + 1] - r - 0.15
            d = (xb - xa) * 0.5
            for yb in ys:
                path = Path([(xa, ya), (xa + d, ya), (xb - d, yb), (xb, yb)],
                            [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
                ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>,head_length=0.4,head_width=0.22",
                                             color=color, lw=0.35, alpha=0.85, zorder=7))
    t(ax, xs[0] - 0.9, y + h - 0.9, "input", size=4.2, color=MUTED, ha="right", va="center")


def recurrence_snapshots(ax, x, y, w, h, color=LSNN, n=4):
    """One recurrent layer at two steps: the neurons that spiked at t - 1 (filled) send their spikes to every neuron of
    the same layer at t (orange fan), which also receives that step's input (grey)."""
    r = 0.95
    ya = [y + 1.4 + k * (h - 6.0) / (n - 1) for k in range(n)]
    xa, xb = x + 3.0, x + w * 0.58
    fired = {0, 2}
    for i in fired:                                   # previous step's spikes -> every neuron now
        for j in range(n):
            arr(ax, (xa + r, ya[i]), (xb - r - 0.15, ya[j]), color=color, lw=0.55, head=1.5)
    for i, yy in enumerate(ya):
        ax.add_patch(Circle((xa, yy), r, fc=color if i in fired else "white", ec=color, lw=0.7, zorder=8))
        ax.add_patch(Circle((xb, yy), r, fc="white", ec=color, lw=0.7, zorder=8))
        arr(ax, (xb + 4.2, yy), (xb + r + 0.2, yy), color=FAINT, lw=0.5, head=1.5)       # this step's input
    t(ax, xb + 4.5, (ya[0] + ya[-1]) / 2, "input", size=4.4, color=MUTED, va="center")
    t(ax, xa, y + h - 2.2, "step t − 1", size=4.4, color=INK, ha="center")
    t(ax, xb, y + h - 2.2, "step t", size=4.4, color=INK, ha="center")


def recurrence_fan(ax, x, y, w, h, color=LSNN, n=8, src=2, seed=3):
    """One recurrent layer at one step: input flows in from the left (grey) into a column of neurons (filled = spiked);
    one example neuron's spike leaves to the right and fans back into every neuron of the same layer (orange curves:
    the recurrence, felt at the next step), and the layer's spikes flow out to the right (grey), completing the
    cycle."""
    from matplotlib.path import Path
    rng = np.random.default_rng(seed)
    top, bot = y + 1.0, y + h - 1.0
    ys = [top + j * (bot - top) / (n - 1) for j in range(n)]
    r = min(0.55, (bot - top) / (n - 1) * 0.40)
    xc = x + w * 0.30                                     # the column
    xi0, xo1 = x + 1.0, x + w - 0.4                       # input starts, output ends
    fired = set(rng.choice(n, 3, replace=False).tolist()) | {src}
    for yy in ys:                                         # input in, output out
        arr(ax, (xi0 + 2.2, yy), (xc - r - 0.15, yy), color=FAINT, lw=0.4, head=1.1)
        arr(ax, (xc + r + 0.1, yy), (xo1, yy), color="#c9ccd3", lw=0.4, head=1.1)
    for j, yy in enumerate(ys):
        ax.add_patch(Circle((xc, yy), r, fc=color if j in fired else "white",
                            ec=LSNN_D if j == src else color, lw=0.9 if j == src else 0.5, zorder=8))
    # the example neuron's spike: out to the right, then back into every neuron of the layer
    xa, ya = xc + r, ys[src]
    span = (xo1 - xc) * 0.62                               # the widest curve's reach
    reach = [span * (0.30 + 0.70 * abs(j - src) / max(src, n - 1 - src)) for j in range(n)]
    for j, yb in enumerate(ys):
        d = reach[j] if j != src else 1.8
        if j == src:                                      # a small loop back into itself
            p = [(xa, ya), (xa + d, ya - 1.6), (xa + d, ya + 1.6), (xa + 0.12, ya + 0.35)]
        else:
            p = [(xa, ya), (xa + d, ya), (xa + d, yb), (xc + r + 0.12, yb)]
        ax.add_patch(FancyArrowPatch(path=Path(p, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                                     arrowstyle="-|>,head_length=0.5,head_width=0.28", color=color, lw=0.5,
                                     alpha=0.9, zorder=7, shrinkA=0, shrinkB=0))
    t(ax, xi0, (top + bot) / 2, "input", size=4.2, color=MUTED, ha="left", va="center", rotation=90)
    t(ax, xo1 + 0.3, (top + bot) / 2, "out", size=4.2, color=MUTED, ha="left", va="center", rotation=90)


# ---------------------------------------------------------------- 2026-12-03: the Speck SNN's memory mechanisms
def delay_copies(ax, x, y, w, h, color=style.COLOR["speck"], delays=(0.0, 0.16, 0.40, 0.80), seed=5):
    """Input delays: one channel's events (top row) and its delayed copies, each shifted right by its delay, so that a
    neuron sees the channel's past at several lags at once (the Speck SNN's counterpart of the synaptic filters)."""
    rng = np.random.default_rng(seed)
    ev = np.sort(rng.choice(np.arange(2, 40), 6, replace=False)) / 100.0      # event times (fraction of w)
    n = len(delays)
    for k, d in enumerate(delays):
        yy = y + 0.8 + k * (h - 1.6) / (n - 1)
        ax.plot([x, x + w], [yy, yy], color="#e3e6ec", lw=0.5, zorder=6)
        for e in ev:
            if e + d < 1.0:
                ax.plot([x + w * (e + d)] * 2, [yy - 0.75, yy + 0.75], color=color, lw=0.8,
                        alpha=1.0 - 0.18 * k, zorder=8)
    for k, lab in enumerate(("0", "40", "100", "200 ms")[:n]):           # Motor's delays, as an example
        t(ax, x - 0.6, y + 0.8 + k * (h - 1.6) / (n - 1), lab, size=3.9, ha="right", va="center")


def soft_reset_trace(ax, x, y, w, h, color=style.COLOR["speck"]):
    """Soft reset, in three phases: input builds the membrane up (with some inhibition) to a first spike; a long stretch
    of inhibition holds it down, at the floor; then strong input drives a train of spikes, each taking away exactly the
    threshold and keeping the rest. The charge above and below zero is shaded (0.3), so each spike's subtraction shows."""
    inp = ([0.28, 0.22, -0.12, 0.30, 0.18, -0.08, 0.30, 0.24]          # build-up, with some inhibition, to a spike
           + [-0.45, -0.5, -0.45, -0.3, -0.2, -0.1, 0.0, -0.05, 0.0, 0.05, 0.0]   # a long inhibition, at the floor
           + [0.72, 0.7, 0.68,                                              # strong input: a spike,
              0.2, -0.15, 0.24, -0.1, 0.18, -0.12, 0.22, 0.45,                  # jittery, below threshold, a spike,
              0.28, -0.12, 0.2, -0.14, 0.26, -0.08, 0.22, 0.5, 0.12])           # jittery again, and a last spike
    floor, thr = -0.9, 1.0
    v, xs, vs, spk = 0.0, [0.0], [0.0], []
    for k, u in enumerate(inp):
        v = max(v + u, floor)
        xs.append(k + 1.0); vs.append(v)
        if v >= thr:                                       # spike: subtract the threshold, keep the remainder
            spk.append((k + 1.0, v))
            v -= thr
            xs.append(k + 1.0); vs.append(v)
    T = len(inp) + 0.5
    lab = 8.0                                              # a column for the three line labels, left of the trace
    x, w = x + lab, w - lab
    X = lambda k: x + w * k / T
    Y = lambda u: y + h * 0.16 + (1.3 - u) / 2.4 * h * 0.84
    xs_, vs_ = np.array([X(k) for k in xs]), np.array(vs)
    ax.fill_between(xs_, [Y(0)] * len(xs_), [Y(u) for u in vs_], color=color, alpha=0.3, lw=0, zorder=6)
    ax.plot(xs_, [Y(u) for u in vs_], color=color, lw=0.9, zorder=8, solid_joinstyle="miter")
    ax.plot([X(0), X(T)], [Y(0)] * 2, color=PLAIN, lw=0.4, zorder=7)                                # zero
    ax.plot([X(0), X(T)], [Y(thr)] * 2, color=PLAIN, lw=0.5, ls=(0, (2, 1.4)), zorder=7)          # threshold
    ax.plot([X(0), X(T)], [Y(floor)] * 2, color=PLAIN, lw=0.5, ls=(0, (0.6, 1.0)), zorder=7)      # floor
    for u, s in ((thr, "threshold"), (0.0, "0"), (floor, "floor")):   # one column, each at its own line
        t(ax, X(0) - 0.6, Y(u), s, size=3.9, ha="right", va="center")
    for k, _ in spk:                                       # the spikes, above
        ax.plot([X(k)] * 2, [y, y + 1.3], color=INK, lw=0.6, zorder=8)


def fast_slow(ax, x, y, w, h, fast=(0.0, 0.5), slow=(0.0, 1.2), cf=style.COLOR["speck"], cs="#d9a640"):
    """Two paths on one chip: A + B read the last 0.5 s (fast), C the top features up to 1.2 s back (slow), as the
    LSNN's adaptive thresholds hold a slower trace of past firing alongside its faster neurons."""
    T = 1.3
    X = lambda s: x + w - w * s / T                     # time runs right to left: now at the right
    for k, ((a, b), c, lab) in enumerate(((fast, cf, "A + B  fast"), (slow, cs, "C  slow"))):
        yy = y + 1.6 + k * (h - 3.2) * 0.62
        ax.add_patch(Rectangle((X(b), yy - 0.9), X(a) - X(b), 1.8, fc=c, ec="none", alpha=0.85, zorder=7))
        t(ax, X(b) - 0.6, yy, lab, size=4.4, color=INK, ha="right", va="center")
    ya = y + h - 0.6
    ax.plot([X(T), X(0)], [ya, ya], color=FAINT, lw=0.5, zorder=6)
    for s, lab in ((0, "0"), (0.5, "0.5"), (1.2, "1.2 s")):
        ax.plot([X(s)] * 2, [ya, ya - 0.5], color=FAINT, lw=0.5, zorder=6)
        t(ax, X(s), ya + 0.2, lab, size=3.9, ha="center", va="top")


def layer_readouts(ax, x, y, w, h, color=style.COLOR["speck"], n=3):
    """Every layer read: each layer's spikes leave a trace on the host (green), and the readout sums them, so the output
    mixes what the shallow and deep layers hold, over overlapping timescales."""
    hx = x + w - 1.0
    cx = np.linspace(x + 1.0, x + w * 0.52, n)
    yc = y + h * 0.62
    for i, c in enumerate(cx):
        hh = h * (0.32 + 0.12 * (i == 1))
        if i:
            ax.plot([cx[i - 1] + 0.6, c - 0.6], [yc, yc], color=FAINT, lw=0.5, zorder=6)
        ax.add_patch(Rectangle((c - 0.6, yc - hh / 2), 1.2, hh, fc=color, ec="none", zorder=7))
        yb = y + 0.6 + i * 0.0
        ax.plot([c, c], [yc - hh / 2, y + 0.9], color=HOST, lw=0.5, zorder=6)
    ax.plot([cx[0], hx - 1.2], [y + 0.9, y + 0.9], color=HOST, lw=0.5, zorder=6)
    ax.add_patch(Rectangle((hx - 1.2, y + 0.2), 1.4, h - 1.2, fc=HOST, ec="none", zorder=7))
    t(ax, hx - 0.5, y + h - 0.7, "host", size=3.9, color=HOST, ha="center", va="top")
    # a trace per layer, decaying, drawn between the network and the host
    tt = np.linspace(0, 1, 40)
    x0, x1 = x + w * 0.58, hx - 2.0
    for i in range(n):
        yy = y + 2.4 + i * (h - 3.6) / n
        v = np.exp(-tt * (2.5 + 2 * i)) * 0.9
        ax.plot(x0 + (x1 - x0) * tt, yy + 1.2 - 1.6 * v, color=color, lw=0.6, alpha=0.5 + 0.25 * i, zorder=7)


def recurrence_loop(ax, x, y, w, h, color=LSNN, n=8, src=2, seed=3, prev="#6b6f78"):
    """One recurrent layer at one step (2026-12-03, the user's layout): a darker grey previous layer (left) feeds the
    orange layer through grey arrows; one example neuron's spike leaves to the right, loops over the top and fans back
    down on the left in nested quarter-ellipse arcs into every neuron of the layer, each joining a grey input arrow
    (the recurrence); each neuron's output juts out to the right as a dotted light-orange arrow over a fainter solid
    one."""
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    rng = np.random.default_rng(seed)
    top, bot = y + 2.6, y + h - 0.6
    ys = [top + j * (bot - top) / (n - 1) for j in range(n)]
    r = min(0.55, (bot - top) / (n - 1) * 0.40)
    span = 9.0 + r + 5.5                                  # previous layer -> outputs' ends
    xp = x + (w - span) / 2                               # previous layer, the drawing centred in its slot
    xc = xp + 9.0                                         # this layer, close to it
    xj = xp + r + 0.9                                     # the fan's spine, just right of the previous layer
    xo = xc + r + 5.5                                     # outputs end (short)
    HEAD = "-|>,head_length=0.8,head_width=0.5"
    fired = set(rng.choice(n, 3, replace=False).tolist()) | {src}
    fired_prev = set(rng.choice(n, 3, replace=False).tolist())
    for j, yy in enumerate(ys):
        ax.add_patch(Circle((xp, yy), r, fc=prev if j in fired_prev else "white", ec=prev, lw=0.5, zorder=8))
        ax.add_patch(FancyArrowPatch((xp + r + 0.1, yy), (xc - r - 0.1, yy), arrowstyle=HEAD, color=FAINT, lw=0.4,
                                     zorder=6, shrinkA=0, shrinkB=0))                        # input
        # output: a faint solid arrow under a dotted light-orange one
        ax.add_patch(FancyArrowPatch((xc + r + 0.1, yy), (xo, yy), arrowstyle="-|>,head_length=1.0,head_width=0.65",
                                     color=LSNN_L, lw=1.3, alpha=0.35, zorder=5, shrinkA=0, shrinkB=0))
        ax.add_patch(FancyArrowPatch((xc + r + 0.1, yy), (xo, yy), arrowstyle=HEAD, color="#e8925a", lw=0.55,
                                     ls=(0, (1.2, 1.0)), zorder=6, shrinkA=0, shrinkB=0))
        ax.add_patch(Circle((xc, yy), r, fc=color if j in fired else "white",
                            ec=LSNN_D if j == src else color, lw=0.9 if j == src else 0.5, zorder=8))
    # the loop: out of the example neuron to the right, up and round over the layer to its top point T, heading left;
    # from T each branch continues round its own half-circle down the left and back right into one neuron, entering
    # along that neuron's grey input arrow (the user's sketch, 2026-12-03)
    K = 0.5523                                            # cubic approximation of a quarter circle
    yT = top - r - 1.7
    xt = xc - r - 1.8                                     # T, above where the branches join the input arrows
    # out of the example neuron: a half-circle up to the top line (as the branches are, mirrored), then left to T
    Sx, Sy = xc + r, ys[src]
    Rl = (Sy - yT) / 2                                    # its radius: half the rise
    cy = yT + Rl
    loop = Path([(Sx, Sy), (Sx + K * Rl, Sy), (Sx + Rl, cy + K * Rl), (Sx + Rl, cy),
                 (Sx + Rl, cy - K * Rl), (Sx + K * Rl, yT), (Sx, yT), (xt, yT)],
                [Path.MOVETO] + [Path.CURVE4] * 6 + [Path.LINETO])
    ax.add_patch(PathPatch(loop, fc="none", ec=color, lw=0.6, zorder=7, capstyle="round"))
    for yy in ys:
        R = (yy - yT) / 2                                 # the half-circle from T (top) to this row (bottom)
        rx = min(R, xt - (xp + r + 0.6))                  # flattened only where the previous layer is in the way
        p = Path([(xt, yT), (xt - K * rx, yT), (xt - rx, yT + R * (1 - K)), (xt - rx, yT + R),
                  (xt - rx, yT + R * (1 + K)), (xt - K * rx, yy), (xt, yy), (xc - r - 0.1, yy)],
                 [Path.MOVETO] + [Path.CURVE4] * 6 + [Path.LINETO])
        ax.add_patch(FancyArrowPatch(path=p, arrowstyle=HEAD, color=color, lw=0.45, alpha=0.9, zorder=7,
                                     shrinkA=0, shrinkB=0))
    t(ax, xp, bot + r + 0.3, "previous\nlayer", size=3.9, color=MUTED, ha="center", va="top")
    t(ax, xo, bot + r + 0.3, "out", size=3.9, color=MUTED, ha="right", va="top")
