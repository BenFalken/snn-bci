"""
How each task shaped its Speck SNN: the design process, read top to bottom (the LSNN's: fig_lsnn_design.py).

    origin       a spiking decoder
    demands      what each task asks of a decoder, numbered (1-3 per task)
    LSNN         one shared network for every task, and the few settings each task changes
    Speck SNN    each task's answer to the same decisions, and the deployed network on the chip's nine cores

Each design choice carries the number of the task property that motivated it. Settings are the final ones (the
snn-decoders configs, the design documents; speech = round 20's V2+C: three networks sharing one chip). Core placement
is sinabs make_config's for each deployed network; a core's fill = inputs x 2^ceil(log2 outputs) / its memory.

    python3 fig_speck_design.py      -> figures/fig_speck_design.{pdf,svg,png}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import style
import design_icons as di

HERE = Path(__file__).parent

INK, MUTED = style.INK, style.MUTED
FAINT = "#9a9ea8"
LSNN, SPECK = style.COLOR["lsnn"], style.COLOR["speck"]
SPECK_B = "#9c6b00"                              # speech's second network
SPECK_C = "#d9a640"                              # speech's third network (V2+C)
SPECK_D = "#a87300"                              # Speck text accent
LSNN_T, SPECK_T = "#fcefe7", "#fdf6e6"
CARD, CARD_E = "white", "#d8dbe2"
DEM_T = "#f3f5f8"
CHIP = "#6a5acd"
HOST = "#5b6170"
BADGE = "#3d4352"

W, H = 183.0, 177.0
GUT = 19.0
GAP = 3.0
CW = (W - GUT - 2 * GAP - 1.0) / 3
COLX = [GUT + i * (CW + GAP) for i in range(3)]
CORE_KB = [16, 16, 16, 32, 32, 64, 64, 16, 16]   # Speck2f weight memory per core (K weights)


def X(i):
    return COLX[i]


# ---------------------------------------------------------------- primitives (mm, y downwards)
def box(ax, x, y, w, h, fc, ec=None, lw=0.6, r=1.6, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc,
                                lw=lw, ls=ls, zorder=z))


def txt(ax, x, y, s, size=6.0, color=INK, weight="normal", ha="left", va="top", style_="normal", z=6):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, fontstyle=style_,
                   zorder=z, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=FAINT, lw=0.7, head=4, z=2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f"-|>,head_length={head * 0.35},"
                                 f"head_width={head * 0.22}", color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def badge(ax, x, y, n, color=BADGE):
    """The number of a task property, as a small filled disc (x, y = its centre)."""
    ax.add_patch(Circle((x, y), 1.15, fc=color, ec="none", zorder=7))
    ax.text(x, y + 0.05, str(n), fontsize=4.6, color="white", fontweight="bold", ha="center", va="center",
            zorder=8)


def items(ax, x, y, lines, dot, size=5.8, step=3.0, extra=0.6):
    """Lines that start with the number of the property they answer (or a plain dot)."""
    for n, s in lines:
        if n:
            badge(ax, x + 1.0, y + 1.1, n)
        else:
            ax.add_patch(Circle((x + 1.0, y + 1.1), 0.42, color=dot, zorder=5, lw=0))
        txt(ax, x + 2.9, y, s, size=size)
        y += step * (s.count("\n") + 1) + extra
    return y


# ---------------------------------------------------------------- mini visuals
def budget_bars(ax, x, y, w, nets, h=2.2, gap=0.6):
    """The 512-input budget per network: one segment per delay tap."""
    for k, (n_ch, taps, color, lab) in enumerate(nets):
        yy = y + k * (h + gap)
        box(ax, x, yy, w, h, "white", ec=FAINT, lw=0.5, r=0.5, z=3)
        for t in range(taps):
            ax.add_patch(Rectangle((x + w * n_ch * t / 512, yy), w * n_ch / 512, h, fc=color, ec="white", lw=0.6,
                                   zorder=4, alpha=0.9))
        if lab:
            txt(ax, x + w + 0.8, yy + h / 2, lab, size=4.1, color=MUTED, va="center")   # rows are tight: stays small


def raster(ax, x, y, w, h, frac, seed, color=SPECK, nx=34, ny=6):
    """One step of input lines; filled cells carry an event (the input's density)."""
    rng = np.random.default_rng(seed)
    on = rng.random((ny, nx)) < frac
    dx, dy = w / nx, h / ny
    for j in range(ny):
        for i in range(nx):
            ax.add_patch(Rectangle((x + i * dx + 0.12, y + j * dy + 0.12), dx - 0.24, dy - 0.24,
                                   fc=color if on[j, i] else "#eceef2", ec="none", zorder=4))


T0, T1 = -1.25, 0.38


def tline(ax, x, y, w, taps, shade=None, traces=None, ahead=None, color=SPECK, skip=()):
    """One time axis for all tasks (s, relative to the output): delay taps (dots), host traces (fading bar), the
    task's own window (shaded)."""
    f = lambda t: x + w * (t - T0) / (T1 - T0)
    ax.plot([f(T0), f(T1)], [y, y], color=FAINT, lw=0.6, zorder=3)
    for t, s in ((-1.2, "−1.2 s"), (-0.8, "−0.8"), (-0.4, "−0.4"), (0.0, "0")):
        ax.plot([f(t)] * 2, [y, y + 0.7], color=FAINT, lw=0.5, zorder=3)
        if t not in skip:
            txt(ax, f(t), y + 1.0, s, size=4.8, color=MUTED, ha="center")
    ax.plot([f(0)] * 2, [y - 3.2, y + 0.7], color=INK, lw=0.7, zorder=4)
    if shade:
        a, b, lab = shade
        ax.add_patch(Rectangle((f(a), y - 2.6), f(b) - f(a), 2.6, fc="#e3e6ec", ec="none", zorder=2))
        txt(ax, (f(a) + f(b)) / 2, y - 2.9, lab, size=4.8, color=MUTED, ha="center", va="bottom")
    if ahead:
        ax.add_patch(Rectangle((f(0), y - 2.6), f(ahead) - f(0), 2.6, fc="#e3e6ec", ec="none", zorder=2))
        txt(ax, f(0) + 0.5, y - 2.9, "look-ahead", size=4.8, color=MUTED, ha="left", va="bottom")
    if traces:
        n = 40
        for k in range(n):
            t = -traces * k / n
            ax.add_patch(Rectangle((f(t - traces / n), y - 2.2), w * (traces / n) / (T1 - T0), 1.2, fc=HOST,
                                   ec="none", alpha=0.55 * (1 - k / n) + 0.05, zorder=3))
        txt(ax, f(-traces), y - 2.6, "host traces", size=4.8, color=HOST, ha="left", va="bottom")
    for t in taps:
        ax.add_patch(Circle((f(t), y), 0.62, fc=color, ec="white", lw=0.4, zorder=6))


def input_axes(ax, x, y0, s, i):
    """The input as a panel with axes: lines (y, rotated label) against time (x, one step bracketed). Speech shows two
    days, each with its learned gain above it, and the time axis broken between them."""
    gx0, gx1 = x + 5.0, x + CW - 2.5
    top, ht = y0 + 2.2, 8.1                            # 8 lines: the axis label fits on one line
    days = s.get("days")
    blocks = [(gx0, gx1)] if not days else [(gx0, (gx0 + gx1) / 2 - 0.7), ((gx0 + gx1) / 2 + 0.7, gx1)]
    for k, (a, b) in enumerate(blocks):
        raster(ax, a, top, b - a, ht, s["frac"], seed=10 + i + 7 * k, nx=int(round(34 * (b - a) / 28.0)), ny=8)
        if days:
            txt(ax, (a + b) / 2, top - 0.35, rf"day {k + 1} · gain $\mathregular{{g_{k + 1}}}$", size=4.7,
                color=SPECK_D, ha="center", va="bottom")
    ya = top + ht + 0.6
    for a, b in blocks:
        ax.plot([a, b], [ya, ya], color=FAINT, lw=0.5, zorder=4)
    if days:
        b2 = blocks[1]
        txt(ax, b2[0] + 0.3, ya + 0.25, "event where z ≥ 0.5", size=4.6, color=INK, ha="left", va="top")
        m = (gx0 + gx1) / 2
        for dx in (-0.45, 0.25):
            ax.plot([m + dx, m + dx + 0.4], [ya + 0.5, ya - 0.5], color=FAINT, lw=0.5, zorder=4)
    di.arr(ax, (gx1 - 0.1, ya), (gx1 + 1.4, ya), color=FAINT, lw=0.5, head=1.2)
    a, b = blocks[0]
    cw = (b - a) / int(round(34 * (b - a) / 28.0))
    ax.plot([gx0, gx0, gx0 + cw, gx0 + cw], [ya + 0.3, ya + 0.75, ya + 0.75, ya + 0.3], color=INK, lw=0.5, zorder=5)
    txt(ax, gx0 + cw + 0.6, ya + 0.25, s["step"], size=4.6, color=INK, va="top")
    txt(ax, gx1 + 1.4, ya + 0.25, "time", size=4.6, color=MUTED, ha="right", va="top")
    ax.plot([gx0 - 0.6] * 2, [top, top + ht], color=FAINT, lw=0.5, zorder=4)
    di.fitted_label(ax, gx0 - 1.2, top + ht / 2, s["ylab"], ht)


def delay_pointers(ax, x, y, w, pts):
    """Thin leaders from the first and last delays (dots on the time axis) down to short labels under the ticks."""
    f = lambda t: x + w * (t - T0) / (T1 - T0)
    for t, lab, ha in pts:
        xt = f(t)
        ax.plot([xt, xt], [y + 0.75, y + 3.9], color=SPECK_D, lw=0.4, zorder=5)
        txt(ax, xt, y + 4.1, lab, size=4.6, color=SPECK_D, ha=ha, va="top")


def jots(ax, items, y):
    """Short notes, each after a small grey dot, side by side under the part of the drawing they describe."""
    for xx, s_ in items:
        ax.add_patch(Circle((xx + 0.5, y), 0.45, fc="#c9cdd6", ec="none", zorder=6))
        txt(ax, xx + 1.4, y, s_, size=5.2, va="center")


def topology(ax, x, y, w, h, nets, n_in, read="last"):
    """The deployed network(s) as columns (height ~ size): the input lines (white), then each layer on the chip; then
    the host readout (green), with an arrow from every layer it reads: the last layer ('last') or every layer ('all')."""
    sub = h / len(nets)
    wc = w - 5.0                                       # the chip's columns; the host readout to their right
    hx = x + w - 1.4
    ends = []
    for k, (layers, color) in enumerate(nets):
        yc = y + k * sub + sub / 2 - 0.8
        cols = [n_in[k]] + layers
        cx = np.linspace(x + 1.0, x + wc - 1.0, len(cols))
        for i, (c, n) in enumerate(zip(cx, cols)):
            hh = min(sub - 3.2, 1.4 + 1.6 * np.log2(max(n, 32) / 32))
            if i:
                ax.plot([cx[i - 1] + 0.7, c - 0.7], [yc, yc], color=FAINT, lw=0.5, zorder=4)
            box(ax, c - 0.7, yc - hh / 2, 1.4, hh, "white" if i == 0 else color, ec=FAINT if i == 0 else color,
                lw=0.5, r=0.5, z=5)
            txt(ax, c, yc + hh / 2 + 0.35, str(n), size=4.5, color=MUTED, ha="center")
            if i and (read == "all" or i == len(cols) - 1):
                ends.append((k, c, yc, hh, i == len(cols) - 1))
    # the host readout: one node, every read layer's spikes into it
    top, bot = y + 0.6, y + h - 2.4
    ym = (top + bot) / 2
    hh_r = min(bot - top, 4.0 + 1.2 * len(nets))
    box(ax, hx - 0.8, ym - hh_r / 2, 1.6, hh_r, di.HOST, ec=di.HOST, lw=0.5, r=0.5, z=5)
    txt(ax, hx, ym + hh_r / 2 + 0.35, "host", size=4.5, color=di.HOST, ha="center")
    if read == "last":                                 # the last layer: straight into the host
        for k, c, yc, hh, last in ends:
            di.read_arrow(ax, (c + 0.7, yc), (hx - 0.8, ym + (yc - ym) * 0.35), color=di.HOST, lw=0.5)
    else:                                              # every layer: a tick up from each into a bus above the network
        for k in sorted({e[0] for e in ends}):
            es = [e for e in ends if e[0] == k]
            yb = min(yc - hh / 2 for _, _, yc, hh, _ in es) - 0.7
            for _, c, yc, hh, _ in es:
                ax.plot([c, c], [yc - hh / 2, yb], color=di.HOST, lw=0.5, zorder=6)
            ax.plot([es[0][1], hx - 1.6], [yb, yb], color=di.HOST, lw=0.5, zorder=6)
            di.read_arrow(ax, (hx - 1.6, yb), (hx - 0.8, ym + (yb - ym) * 0.45), color=di.HOST, lw=0.5)


def core_map(ax, x, y, placement, s=4.4, g=0.7):
    """Speck2f's nine cores by index (3 x 3), each labelled with its weight memory; a used core is filled by the
    share of that memory its layer takes, coloured by network, the layer named inside."""
    box(ax, x - 1.0, y - 1.0, 3 * s + 2 * g + 2.0, 3 * s + 2 * g + 2.0, "white", ec=CHIP, lw=0.7, r=1.0,
        ls=(0, (3, 2)), z=3)
    for c in range(9):
        cx, cy = x + (c % 3) * (s + g), y + (c // 3) * (s + g)
        ax.add_patch(Rectangle((cx, cy), s, s, fc="#f1f2f5", ec="#cfd3db", lw=0.4, zorder=4))
        if c in placement:
            lab, frac, color = placement[c]
            ax.add_patch(Rectangle((cx, cy + s * (1 - frac)), s, s * frac, fc=color, ec="none", zorder=5))
            ax.text(cx + s / 2, cy + s * 0.64, lab, fontsize=4.3, color="white", fontweight="bold",
                    ha="center", va="center", zorder=6)
        ax.text(cx + s / 2, cy + 0.25, f"{CORE_KB[c]}K", fontsize=3.2,
                color="white" if c in placement and placement[c][1] > 0.85 else MUTED, ha="center", va="top",
                zorder=6).set_fontsize(3.9)                # set after drawing: a tag in a small box, below the floor
    ax.text(x + (3 * s + 2 * g) / 2, y + 3 * s + 2 * g + 1.4, "Speck2f cores", fontsize=4.5, color=CHIP,
            ha="center", va="top", zorder=6)


def lsnn_icon(ax, x, y, width_n, h=7.5):
    hh = 2.2 + 1.5 * np.log2(width_n / 128)
    for i in range(2):
        cx = x + 1.2 + i * 4.2
        box(ax, cx - 0.9, y + h - hh, 1.8, hh, "white", ec=LSNN, lw=0.6, r=0.7, z=5)
        ax.add_patch(FancyArrowPatch((cx - 0.5, y + h - hh - 0.1), (cx + 0.5, y + h - hh - 0.1),
                                     connectionstyle="arc3,rad=-1.4", arrowstyle="-|>,head_length=0.8,head_width=0.5",
                                     color=LSNN, lw=0.6, zorder=6))
    ax.plot([x + 2.1, x + 4.5], [y + h - 1.0] * 2, color=FAINT, lw=0.5, zorder=4)


def mem_bar(ax, x, y, w, val, vmax, label, color=LSNN):
    box(ax, x, y, w, 1.9, "#f1e3da", r=0.5, z=3)
    box(ax, x, y, max(w * val / vmax, 0.8), 1.9, color, r=0.5, z=4)
    txt(ax, x + max(w * val / vmax, 0.8) + 1.0, y - 0.25, label, size=5.6, weight="bold")


def use(n_in, n_out, core):
    """A layer's share of its core's weight memory."""
    return min(1.0, n_in * 2 ** int(np.ceil(np.log2(n_out))) / (CORE_KB[core] * 1024))


# ---------------------------------------------------------------- content
TASKS = [
    ("Motor (I, II)", "Hand velocity every 4 ms, 96 channels of M1",
     ["M1 leads the hand by ~160 ms", "Velocity is smooth, and coded by\nbroadly tuned populations",
      "Tuning drifts between sessions"]),
    ("Audio", "A 128-band spectrum every 40 ms,\n96 channels of auditory cortex",
     ["Responses follow the sound within\ntens of milliseconds", "Spikes in at 4 ms, a graded\n"
      "spectrum out every 40 ms", "Responses shift from day to day"]),
    ("Speech", "Phonemes every 80 ms, 256 features\nof speech motor cortex",
     ["A phoneme unfolds over ~100 ms,\na word over several hundred", "256 features, the densest input of all",
      "19 recording days, one decoder"]),
]

LSNN_CARDS = [
    (256, [(0, "2 × 256 neurons, a step every 4 ms"), (2, "Two smoothing readout stages"),
           (3, "Pre-trained on the other sessions,\nthen fine-tuned: the largest gain\n(RMSE 37.3 → 32.0 mm/s)")],
     5, "recurrence +5%"),
    (256, [(1, "Reads real 4 ms spike times:\nten steps per 40 ms output"),
           (2, "A leaky readout to 128 bands"),
           (3, "4 ms spikes, not 40 ms counts:\nlevel with the LSTM and GRU")],
     5, "4 ms spikes +5%"),
    (1024, [(1, "2 × 1,024: width and recurrence\ncarry the memory a word needs"),
            (0, "An output every 80 ms, CTC"),
            (3, "A learned gain per channel and day,\nall 19 days trained together")],
     53, "recurrence +53%"),
]

C1, C2, C3 = SPECK, SPECK_B, SPECK_C
SPECK_COLS = [
    dict(btitle="96 channels × 4 delays = 384", bars=[(96, 4, C1, "")],
         frac=0.062, ylab="96 channels", step="4 ms step",
         taps=[0, -0.04, -0.10, -0.20], shade=(-0.20, -0.12, "M1 lead"), traces=None, ahead=None,
         ptrs=[(-0.20, "200 ms", "center")], skip=(),
         nets=[([128, 256, 256, 36], C1)], n_in=[384],
         cores={5: ("L1", use(384, 128, 5), C1), 3: ("L2", use(128, 256, 3), C1), 6: ("L3", use(256, 256, 6), C1),
                0: ("out", use(256, 36, 0), C1)},
         ctxt="four layers on four cores; the last holds\n36 output neurons, 18 per axis",
         rj=[(0.0, "36 outputs, smoothed"), (0.5, "velocity (x, y)")],
         cal="× 0.5 to 1", cal2="Jenkins × 1 to 1.5", cal3="readout refit", extra=(3, "one network per session")),
    dict(btitle="48 channels × 9 delays = 432", bars=[(48, 9, C1, "")],
         frac=0.10, ylab="48 channels", step="4 ms step",
         taps=[0.32, 0.16, 0.08, 0.04, 0, -0.04, -0.08, -0.16, -0.32], shade=None, traces=None, ahead=0.32,
         ptrs=[(-0.32, "−320 ms", "left"), (0.32, "+320 ms", "right")], skip=(),
         nets=[([128, 256, 256], C1)], n_in=[432],
         cores={5: ("L1", use(432, 128, 5), C1), 3: ("L2", use(128, 256, 3), C1), 6: ("L3", use(256, 256, 6), C1)},
         ctxt="three layers on three cores; the graded\noutput is decoded on the host",
         rj=[(0.0, "last layer, smoothed"), (0.40, "128 mel bands")],
         cal="× 1.5", cal2="", cal3="readout refit", extra=(3, "no per-day normalization")),
    dict(btitle="256 features × 4 delays as two\nnetworks, + the top 64 × 4",
         bars=[(128, 4, C1, "A: top 128"), (128, 4, C2, "B: other 128"), (64, 4, C3, "C: top 64")],
         frac=0.26, ylab="256 features", step="20 ms step", days=True,
         taps=[0, -0.08, -0.26, -0.30, -0.50, -0.60, -1.20], shade=None, traces=1.2, ahead=None,
         ptrs=[(-0.50, "A, B: 0.5 s", "center"), (-1.20, "C: 1.2 s", "left")], skip=(-1.2,),
         nets=[([128, 256, 64], C1), ([128, 256, 64], C2), ([64, 256, 64], C3)], n_in=[512, 512, 256],
         cores={5: ("A1", use(512, 128, 5), C1), 3: ("A2", use(128, 256, 3), C1), 0: ("A3", use(256, 64, 0), C1),
                6: ("B1", use(512, 128, 6), C2), 4: ("B2", use(128, 256, 4), C2), 1: ("B3", use(256, 64, 1), C2),
                2: ("C1", use(256, 64, 2), C3), 7: ("C2", use(64, 256, 7), C3), 8: ("C3", use(256, 64, 8), C3)},
         ctxt="three networks side by side, meeting only\nin the host readout; all nine cores", read="all",
         rj=[(0.0, "every layer’s traces"), (0.40, "41 phoneme classes")],
         cal="× 1.5", cal2="", cal3="readout refit", extra=(3, "a learned gain per channel and day")),
]


# ---------------------------------------------------------------- figure
def draw_header(ax):
    """The origin node and the numbered task demands (shared by the Speck and LSNN design figures); returns the
    demands row's bottom (mm)."""
    # ---- origin
    ow, oh = 92, 12.0
    ox, oy = GUT + (W - GUT - 1.5) / 2 - ow / 2, 1.2
    box(ax, ox, oy, ow, oh, "white", ec=INK, lw=0.8, r=2.2, z=3)
    for k in range(5):
        yy = oy + 2.4 + k * 1.65
        for t in np.random.default_rng(k + 3).random(5) * 9:
            ax.plot([ox + 3 + t] * 2, [yy, yy + 1.0], color=INK, lw=0.6, zorder=4)
    arrow(ax, ox + 13.5, oy + oh / 2, ox + 17.3, oy + oh / 2, color=INK, lw=0.6, head=3)
    ax.add_patch(Circle((ox + 20.4, oy + oh / 2), 2.1, fc="white", ec=INK, lw=0.7, zorder=4))
    ax.plot([ox + 19.3, ox + 20.4, ox + 20.4, ox + 21.5], [oy + oh / 2 + 0.9, oy + oh / 2 + 0.9,
            oy + oh / 2 - 0.9, oy + oh / 2 - 0.9], color=INK, lw=0.5, zorder=5)
    arrow(ax, ox + 23.0, oy + oh / 2, ox + 26.8, oy + oh / 2, color=INK, lw=0.6, head=3)
    tt = np.linspace(0, 1, 60)
    ax.plot(ox + 27.6 + 7 * tt, oy + oh / 2 - 1.8 * np.sin(2 * np.pi * 1.3 * tt) * np.exp(-tt), color=INK,
            lw=0.7, zorder=4)
    txt(ax, ox + 38.0, oy + oh / 2, "A spiking decoder", size=8.4, weight="bold", va="center")

    # ---- demands
    dy, dh = 20.0, 22.5
    txt(ax, 1.2, dy + 1.2, "What the\ntask\ndemands", size=6.3, weight="bold")
    bus = oy + oh + 2.2
    ax.plot([ox + ow / 2] * 2, [oy + oh, bus], color=FAINT, lw=0.7, zorder=2)
    ax.plot([X(0) + CW / 2, X(2) + CW / 2], [bus, bus], color=FAINT, lw=0.7, zorder=2)
    for i, (name, what, facts) in enumerate(TASKS):
        x = X(i)
        arrow(ax, x + CW / 2, bus, x + CW / 2, dy - 0.3)
        box(ax, x, dy, CW, dh, DEM_T, r=1.8, z=2)
        txt(ax, x + 2.2, dy + 1.8, name, size=7.8, weight="bold")
        items(ax, x + 2.0, dy + 6.2, [(k + 1, f) for k, f in enumerate(facts)], INK, size=5.8)

    return dy + dh


def taper_arrow(ax, p0, p1, color, w_tail=1.1, w_head=0.5, a_tail=0.15, a_head=1.0, head=0.95, z=6):
    """A thick arrow from p0 (its base) to p1: narrow and opaque at the head, widening and fading toward the base (one
    shape, filled with a smooth gradient along the arrow)."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Polygon
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.hypot(*d)
    u = d / L
    nrm = np.array([-u[1], u[0]])
    end = p1 - u * head
    hw = w_head * 2.0
    shape = Polygon([p0 + nrm * w_tail / 2, end + nrm * w_head / 2, end + nrm * hw / 2, p1, end - nrm * hw / 2,
                     end - nrm * w_head / 2, p0 - nrm * w_tail / 2], closed=True, fc="none", ec="none")
    ax.add_patch(shape)
    pts = np.array(shape.get_xy())
    x0, x1, y0, y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
    gx, gy = np.meshgrid(np.linspace(x0, x1, 120), np.linspace(y0, y1, 60))
    t = np.clip(((gx - p0[0]) * u[0] + (gy - p0[1]) * u[1]) / max(L - head, 1e-6), 0, 1)
    img = np.zeros(gx.shape + (4,))
    img[..., :3] = to_rgb(color)
    img[..., 3] = a_tail + (a_head - a_tail) * t ** 1.3
    im = ax.imshow(img, extent=[x0, x1, y0, y1], origin="lower", interpolation="bilinear", zorder=z, aspect="auto")
    im.set_clip_path(shape)


def ribbon(ax, pts, wd, al, color, head=None, z=4):
    """A ribbon along the polyline pts with a width and an opacity per point (one shape, a smooth gradient), ending in
    an arrowhead of length `head` if given (the head is part of the same shape, at the last point's opacity)."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Polygon
    P, wd, al = np.asarray(pts, float), np.asarray(wd, float), np.asarray(al, float)
    tip = P[-1].copy()
    if head:
        s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        keep = s_ <= s_[-1] - head
        P, wd, al = P[keep], wd[keep], al[keep]
    tang = np.gradient(P, axis=0)
    tang /= np.hypot(*tang.T)[:, None]
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    half = wd[:, None] / 2
    mid = [P[-1] + nrm[-1] * wd[-1] * 1.05, tip, P[-1] - nrm[-1] * wd[-1] * 1.05] if head else []
    outline = np.vstack([P + nrm * half] + ([np.array(mid)] if head else []) + [(P - nrm * half)[::-1]])
    shape = Polygon(outline, closed=True, fc="none", ec="none")
    ax.add_patch(shape)
    x0, y0 = outline.min(0)
    x1, y1 = outline.max(0)
    nx = int(np.clip((x1 - x0) * 30, 40, 400)); ny = int(np.clip((y1 - y0) * 30, 20, 300))
    gx, gy = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    C = np.vstack([P, tip]) if head else P
    A = np.concatenate([al, [al[-1]]]) if head else al
    d2 = (gx[..., None] - C[:, 0]) ** 2 + (gy[..., None] - C[:, 1]) ** 2
    img = np.zeros(gx.shape + (4,))
    img[..., :3] = to_rgb(color)
    img[..., 3] = A[np.argmin(d2, axis=-1)]                # each pixel: the opacity at its nearest path point
    im = ax.imshow(img, extent=[x0, x1, y0, y1], origin="lower", interpolation="bilinear", zorder=z, aspect="auto")
    im.set_clip_path(shape)


def merging_ribbons(ax, feeders, trunk, color, w_feed=0.32, w_join=1.25, w_head=0.6, a_feed=0.35, a_tail=0.35,
                    a_head=0.85, head=1.0, z=4):
    """Several thin strands (feeders, each ending where the trunk starts) that widen as they run in and merge into one
    trunk ribbon, narrowing and darkening to its arrowhead: drawn as one strand per feeder continued along the trunk,
    their opacities set so that the overlapping trunk shows the intended gradient."""
    T = np.asarray(trunk, float)
    sT = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(T, axis=0).T))])
    uT = sT / sT[-1]
    aT = a_tail + (a_head - a_tail) * uT ** 1.2            # the trunk's opacity, all strands together
    n = len(feeders)
    aT1 = 1 - (1 - aT) ** (1 / n)                          # each strand's share of it
    wT = w_join + (w_head - w_join) * uT
    for F in feeders:
        F = np.asarray(F, float)
        sF = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(F, axis=0).T))])
        uF = sF / sF[-1]
        wF = w_feed + (w_join - w_feed) * uF ** 1.5
        aF = a_feed + (aT1[0] - a_feed) * uF ** 2          # visible as a strand, fading to its share at the join
        ribbon(ax, np.vstack([F, T[1:]]), np.concatenate([wF, wT[1:]]), np.concatenate([aF, aT1[1:]]), color,
               head=head, z=z)


def _bez(p0, p1, p2, p3, n=40):
    u = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = (np.asarray(q, float) for q in (p0, p1, p2, p3))
    return (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * p3


def fast_slow_paths(ax, x, y, w, h):
    """Speech's fast and slow paths as one network: three layers of stacked neurons, each layer's upper neurons the fast
    networks A + B (dark), its lower ones the slow network C (light), as they share the chip. A timeline of the input's
    past (now at its right end) feeds them: A + B's taps reach 0.5 s back (0, 80, 260, 500 ms), C's 1.2 s (0, 300,
    600, 1,200 ms). Each lane is one continuous arrow under the layers: its taps fan in, it bends up (fast) or down
    (slow) to its neurons, runs straight through the layers, and the two merge at the host readout (green)."""
    from matplotlib.path import Path as MP
    x, w = x + 3.2, w - 3.2                                # room for the timeline's "-1.2 s"
    tw = w * 0.21
    T0s = 1.2
    tx = lambda t: x + tw * (1 - t / T0s)
    top, bot = y + 1.4, y + h - 2.8
    n_f, n_s = 5, 3                                        # neurons per layer drawn: fast above, slow below
    ys = np.linspace(top, bot, n_f + n_s)
    r = (ys[1] - ys[0]) * 0.42
    yf, ysl = ys[:n_f].mean(), ys[n_f:].mean()             # the lanes' centres
    ym = (ys[n_f - 1] + ys[n_f]) / 2                       # the timeline, between the lanes
    cols = np.linspace(x + tw + 7.2, x + w - 6.4, 3)       # the three layers
    hx = x + w - 0.9                                       # the host
    ax.plot([tx(T0s), tx(0)], [ym, ym], color=FAINT, lw=0.5, zorder=6)
    for t_, lab in ((1.2, "−1.2 s"), (0, "0")):
        txt(ax, tx(t_) + (-0.4 if t_ else 0.4), ym, lab, size=3.9, color=MUTED, ha="right" if t_ else "left",
            va="center")
    lanes = [((0.0, 0.08, 0.26, 0.5), SPECK_B, -1, yf), ((0.0, 0.3, 0.6, 1.2), SPECK_C, +1, ysl)]
    for taps, col, sgn, yl in lanes:
        g = np.array([tx(0) + 2.6, ym + sgn * 2.3])        # where this lane's taps join its trunk
        feeders = []
        for t_ in taps:
            ax.add_patch(Circle((tx(t_), ym + sgn * 0.55), 0.42, fc=col, ec="white", lw=0.3, zorder=8))
            st = (tx(t_), ym + sgn * 0.85)
            feeders.append(_bez(st, (st[0], g[1]), (g[0] - 0.45 * (g[0] - st[0]), g[1]), g, n=30))
        a0 = (cols[0] - r - 0.6, yl)                       # the lane, entering layer 1
        a1 = (cols[-1] + r + 1.2, yl)                      # ... leaving layer 3
        tip = (hx - 0.85, ym + sgn * 0.7)                  # both merge at the host
        trunk = np.vstack([_bez(g, (g[0] + 0.55 * (a0[0] - g[0]), g[1]), (a0[0] - 0.55 * (a0[0] - g[0]), yl), a0),
                           np.linspace(a0, a1, 40)[1:],
                           _bez(a1, (a1[0] + 1.6, yl), (tip[0] - 1.6, tip[1]), tip)[1:]])
        merging_ribbons(ax, feeders, trunk, col)
    for c in cols:                                         # each layer: fast above, slow below, one see-through body
        box(ax, c - r - 0.45, top - r - 0.45, 2 * r + 0.9, bot - top + 2 * r + 0.9, "#f6ecd2", ec="#e5d3a6", lw=0.4,
            r=0.8, z=5)
        ax.patches[-1].set_alpha(0.45)
        for j, yy in enumerate(ys):
            col = SPECK_B if j < n_f else SPECK_C
            ax.add_patch(Circle((c, yy), r, fc=col, ec="white", lw=0.3, zorder=8))
    txt(ax, cols[1], top - r - 0.6, "A + B: fast", size=4.4, color=SPECK_B, ha="center", va="bottom")
    txt(ax, cols[1], bot + r + 0.6, "C: slow", size=4.4, color=SPECK_D, ha="center", va="top")
    box(ax, hx - 0.8, ym - 2.4, 1.6, 4.8, di.HOST, ec=di.HOST, lw=0.4, r=0.4, z=8)
    txt(ax, hx, ym + 2.7, "host", size=3.9, color=di.HOST, ha="center")


def every_layer_read(ax, x, y, w, h, sizes=(512, 128, 256, 64)):
    """Speech's readout of every layer, drawn as the speech networks on the chip below: the input lines (white), the
    three layers (height ~ size), and a green strand rising from each layer that merges with the others into one
    gradient ribbon into the host readout."""
    cx = np.linspace(x + 1.5, x + w * 0.70, len(sizes))
    yc = y + h * 0.62
    tops = []
    for i, (c, n) in enumerate(zip(cx, sizes)):
        hh = min(h - 6.0, 1.6 + 1.6 * np.log2(max(n, 32) / 32))
        if i:
            ax.plot([cx[i - 1] + 0.7, c - 0.7], [yc, yc], color=FAINT, lw=0.5, zorder=4)
        box(ax, c - 0.7, yc - hh / 2, 1.4, hh, "white" if i == 0 else SPECK, ec=FAINT if i == 0 else SPECK, lw=0.5,
            r=0.5, z=5)
        txt(ax, c, yc + hh / 2 + 0.35, str(n), size=4.5, color=MUTED, ha="center")
        tops.append((c, yc - hh / 2 - 0.2))
    hx = x + w - 1.2
    hh = 6.0
    box(ax, hx - 0.8, yc - hh / 2, 1.6, hh, di.HOST, ec=di.HOST, lw=0.5, r=0.5, z=5)
    txt(ax, hx, yc + hh / 2 + 0.35, "host", size=4.5, color=di.HOST, ha="center")
    yb = y + 0.9                                           # the strands rise to here, then run right
    g = np.array([cx[-1] + 1.6, yb])
    feeders = [_bez((c, t), (c, yb + 0.25 * (t - yb)), (c + 0.5 * (g[0] - c), yb), g, n=40) for c, t in tops[1:]]
    trunk = _bez(g, (hx - 0.4, yb), (hx, yb), (hx, yc - hh / 2 - 0.1), n=40)
    merging_ribbons(ax, feeders, trunk, di.HOST, w_feed=0.3, w_join=1.1, w_head=0.55, a_feed=0.45, a_tail=0.3,
                    a_head=0.9, head=0.9, z=6)


def ring_buffer(ax, x, y, w, h, taps=(0, 5, 12, 25), ms=(0, 40, 100, 200), seed=7):
    """The host's ring buffer (after fig_speck_pipeline.py, in the chip's colours): each channel's last 200 ms of 0/1
    events, one column written per 4 ms step; every step, the columns at the delays (now, 40, 100, 200 ms back) are
    read out side by side as the chip's input lines."""
    rng = np.random.default_rng(seed)
    ny, nx = 6, 26
    buf = rng.random((ny, nx)) < 0.16
    bw, bh = w * 0.56, h - 4.4                             # the buffer
    bx, by = x, y + 2.4
    cw, ch = bw / nx, bh / ny
    shades = ["#6e4a00", "#9c6b00", "#c9921c", "#e3bd5f"]  # now -> 200 ms back
    for j in range(ny):
        for i in range(nx):
            ax.add_patch(Rectangle((bx + i * cw + 0.06, by + j * ch + 0.06), cw - 0.12, ch - 0.12,
                                   fc=SPECK if buf[j, i] else "#f3ecda", ec="none", zorder=5))
    for d, m, c in zip(taps, ms, shades):                  # the taps: newest at the right
        xc = bx + (nx - 1 - d) * cw
        ax.add_patch(Rectangle((xc, by), cw, bh, fill=False, ec=c, lw=0.8, zorder=6))
        txt(ax, xc + cw / 2, by - 0.25, f"{m} ms" if m == ms[-1] else f"{m}", size=3.8, color=c, ha="center",
            va="bottom")
    txt(ax, bx + bw / 2, by + bh + 0.35, "ring buffer (host)", size=3.9, color=MUTED, ha="center")
    # the tapped columns, side by side: the chip's input lines
    ix = bx + bw + 2.6
    iw = cw * 1.2
    for k, (d, c) in enumerate(zip(taps, shades)):
        col = buf[:, nx - 1 - d]
        x0 = ix + k * (iw + 0.55)
        for j in range(ny):
            ax.add_patch(Rectangle((x0 + 0.05, by + j * ch + 0.06), iw - 0.1, ch - 0.12,
                                   fc=SPECK if col[j] else "#f3ecda", ec="none", zorder=5))
        ax.add_patch(Rectangle((x0, by), iw, bh, fill=False, ec=c, lw=0.8, zorder=6))
    di.arr(ax, (bx + bw + 0.5, by + bh / 2), (ix - 0.5, by + bh / 2), color=FAINT, lw=0.5, head=1.4)
    iend = ix + 4 * (iw + 0.55) - 0.55
    txt(ax, (ix + iend) / 2, by + bh + 0.35, "input lines", size=3.9, color=MUTED, ha="center")
    # into the chip
    cx0 = iend + 1.6
    di.arr(ax, (iend + 0.2, by + bh / 2), (cx0 - 0.1, by + bh / 2), color=FAINT, lw=0.5, head=1.4)
    ax.add_patch(FancyBboxPatch((cx0, by), x + w - cx0, bh, boxstyle="round,pad=0,rounding_size=0.5", fc="#f1eefb",
                                ec=CHIP, lw=0.6, ls=(0, (2, 1.2)), zorder=5))
    txt(ax, (cx0 + x + w) / 2, by + bh / 2, "Speck", size=4.2, color=CHIP, ha="center", va="center").set_fontsize(4.6)


def core_box(ax, x, y, w, h):
    """The Speck SNN's four memory mechanisms, in the order of the LSNN figure's top row, so that each sits roughly under
    the LSNN mechanism it stands in for: soft reset (recurrence), every layer read (the LSNN reads both layers), the
    fast and slow paths (the adaptive threshold) and the input delays (synaptic filters). Each carries a note,
    "Inspired by:" and that mechanism in the LSNN's colour."""
    box(ax, x, y, w, h, "white", ec=SPECK, lw=0.7, r=1.8, z=2)
    heads = [("soft reset", "recurrence"),
             ("every layer read (speech)", "readout of both layers"),
             ("fast and slow paths (speech)", "adaptive threshold"),
             ("input delays", "synaptic filters")]
    pw = (w - 6.0 - 3 * 4.0) / 4
    rend = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    for k, (head, src) in enumerate(heads):
        px = x + 3.0 + k * (pw + 4.0)
        txt(ax, px, y + 1.8, head, size=5.6, weight="bold", color=SPECK_D)
        lead = txt(ax, px, y + 4.6, "Inspired by: ", size=4.6, color=MUTED)
        x_end = inv.transform(lead.get_window_extent(rend).get_points())[1, 0]
        txt(ax, x_end, y + 4.6, src, size=4.6, color=LSNN, weight="bold")
        gx, gy, gw, gh = px + 0.3, y + 8.0, pw * 0.86, h - 9.6
        if k == 0:
            di.soft_reset_trace(ax, gx, gy, gw, gh)
        elif k == 1:                                   # as the speech network on the chip, below: every layer read
            every_layer_read(ax, gx + 1.0, gy - 0.4, gw * 0.75, gh + 1.2)
        elif k == 2:
            fast_slow_paths(ax, gx, gy + 0.2, gw, gh + 0.6)
        else:
            ring_buffer(ax, gx, gy, pw - 1.0, gh + 0.6)


def main():
    style.apply()
    style.enlarge_text()
    plt.rcParams["font.sans-serif"] = ["Arial", "Arial Unicode MS", "DejaVu Sans"]   # true bold, arrow glyphs
    fig = plt.figure(figsize=(W * style.MM, H * style.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    sy = 1.0
    cy, ch = sy + 1.5, 24.0
    rows, y = {}, cy + ch + 11.0
    for k, h in (("enc", 14.1), ("bud", 10.0), ("mem", 11.0), ("chip", 21.5), ("read", 13.0)):
        rows[k] = (y, h)
        y += h + 1.6
    sh = y + 0.4 - sy
    box(ax, 0.5, sy, W - 1.0, sh, SPECK_T, r=2.5, z=0)
    txt(ax, 1.2, cy + 0.8, "Speck\nSNN", size=8.2, weight="bold", color=SPECK_D)
    core_box(ax, GUT, cy, W - GUT - 1.5, ch)
    gl = dict(enc="Input", bud="Input budget", mem="Memory", chip="On the chip", read="Host readout")
    for k, a in gl.items():
        txt(ax, 1.2, rows[k][0] + 0.2, a, size=6.0, weight="bold")
    top, bot = rows["enc"][0] - 7.0, rows["read"][0] + rows["read"][1] + 1.2
    for i, s in enumerate(SPECK_COLS):
        x = X(i)
        arrow(ax, x + CW / 2, cy + ch, x + CW / 2, top - 0.3, color=SPECK)
        box(ax, x, top, CW, bot - top, CARD, ec=CARD_E, lw=0.5, r=1.6, z=1)
        txt(ax, x + 2.0, top + 1.6, TASKS[i][0], size=7.0, weight="bold")
        for k in ("bud", "mem", "chip", "read"):
            ax.plot([x + 2.0, x + CW - 2.0], [rows[k][0] - 1.0] * 2, color="#eceef2", lw=0.5, zorder=2)
        # input: the events, and what is done to them first
        y0 = rows["enc"][0]
        input_axes(ax, x, y0, s, i)
        # budget
        y0 = rows["bud"][0]
        txt(ax, x + 2.0, y0, s["btitle"], size=5.7, weight="bold")
        two = len(s["bars"]) >= 2
        budget_bars(ax, x + 2.0, y0 + (5.6 if two else 3.6), CW - (19.0 if two else 4.0), s["bars"],
                    h=(0.95 if len(s["bars"]) > 2 else 1.5) if two else 2.6, gap=0.85 if len(s["bars"]) > 2 else 0.6)
        if not two:
            txt(ax, x + CW - 2.0, y0 + 6.8, "512", size=4.8, color=MUTED, ha="right")
        # memory: the delays (dots) and, for speech, the host traces; the text says only what is drawn
        y0 = rows["mem"][0]
        tline(ax, x + 2.0, y0 + 4.3, CW - 4.0, s["taps"], shade=s["shade"], traces=s["traces"], ahead=s["ahead"], skip=s["skip"])
        delay_pointers(ax, x + 2.0, y0 + 4.3, CW - 4.0, s["ptrs"])
        # on the chip: the network, and where it sits
        y0, h0 = rows["chip"]
        topology(ax, x + 1.6, y0 + 0.2, 26.0, h0 - 2.4, s["nets"], s["n_in"], s.get("read", "last"))
        core_map(ax, x + CW - 18.6, y0 + 1.2, s["cores"])
        # readout
        y0 = rows["read"][0]
        # ① the traces read (motor: the 36 outputs, smoothed twice), ② what they are mapped to (every task: a linear
        # map fitted to the chip model's spikes; Motor (I) since 2026-12-02, a population vector until then)
        xe = di.trace_readout(ax, x + 3.2, y0, 15.0, 7.5, stages=2 if i == 0 else 1, color=SPECK_D)
        di.badge(ax, x + 1.6, y0 + 3.8, 1)
        di.arr(ax, (xe + 0.8, y0 + 3.8), (xe + 3.4, y0 + 3.8))
        di.badge(ax, xe + 5.0, y0 + 3.8, 2)
        ox = xe + 6.4
        ow = CW - (ox - x) - 2.0
        if i == 0:                                       # velocity, as in the LSNN figure
            tt = np.linspace(0, 1, 60)
            v = 0.6 * np.sin(2 * np.pi * 1.2 * tt) + 0.3 * np.sin(2 * np.pi * 2.6 * tt + 1)
            ax.plot(ox + ow * tt, y0 + 3.8 - 2.6 * v, color=di.INK, lw=0.9, zorder=8)
        elif i == 1:
            di.spectrogram(ax, ox, y0 + 0.4, ow, 7.0)
        else:
            di.phoneme_scores(ax, ox, y0, ow, 9.0, color=SPECK_D)
        di.numbered_notes(ax, [(x + 2.0, s["rj"][0][1]), (ox - 1.0, s["rj"][1][1])], y0 + 10.4)

    # ---- the rule
    end = sy + sh
    Hn = end + 1.5                                       # the figure ends with the band (no header, no closing note)
    fig.set_size_inches(W * style.MM, Hn * style.MM)
    ax.set_ylim(Hn, 0)
    print("layout bottom (mm):", round(Hn, 1))
    style.save(fig, HERE / "figures" / "fig_speck_design")


if __name__ == "__main__":
    main()
