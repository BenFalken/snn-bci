"""
How each task shaped its LSNN, the counterpart of fig_speck_design.py: the same origin and numbered task demands, then
one shared network (drawn: recurrent layers, the 90/10 adaptive split, the adaptive threshold, the synaptic filters)
and each task's answer to the same decisions, with a picture for each: input, network, memory, readout, training.

Settings from the snn-decoders configs (motor_lsnn, audio_lsnn, speech_lsnn) and the design documents.

    python3 fig_lsnn_design.py      -> figures/fig_lsnn_design.{pdf,svg,png}
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import style
import design_icons as di
from fig_speck_design import CARD, CARD_E, CW, FAINT, GUT, INK, LSNN, MUTED, T0, T1, W, X, arrow, box, raster, txt

HERE = Path(__file__).parent
LSNN_T = "#fcefe7"
LSNN_D = "#b84a00"
H = 183.0


def topology(ax, x, y, w, h, n_in, hidden, n_out, lab):
    """Input -> two recurrent layers (a loop over each) -> output neurons reading both layers."""
    cols = [n_in] + hidden + [n_out]
    cx = np.linspace(x + 1.5, x + w - 1.5, 4)
    yc = y + h / 2 + 2.0
    hs = [min(h - 7.0, 1.6 + 1.6 * np.log2(max(n, 32) / 32)) for n in cols]
    for i, (c, n, hh) in enumerate(zip(cx, cols, hs)):
        if i:
            if i < 3:                                  # feedforward; the output's inputs are the read arrows below
                ax.plot([cx[i - 1] + 0.8, c - 0.8], [yc, yc], color=FAINT, lw=0.5, zorder=4)
        fc, ec = (("white", FAINT) if i == 0 else (LSNN, LSNN) if i in (1, 2) else ("#5b6170", "#5b6170"))
        box(ax, c - 0.8, yc - hh / 2, 1.6, hh, fc, ec=ec, lw=0.5, r=0.5, z=5)
        if i in (1, 2):
            di.self_loop(ax, c, yc - hh / 2, width=1.3, height=2.8)      # recurrence: back into the same layer
        if i == 0:
            txt(ax, c, yc + hh / 2 + 0.4, f"{n:,}", size=5.2, color=INK, ha="center")
        elif i < 3:                                    # beside the column, clear of the layer-1 read line below it
            txt(ax, c + 1.0, yc + hh / 2 - 1.8, f"{n:,}", size=5.2, color=LSNN_D, ha="left")
        else:                                          # the output's label beside it, clear of the read arrows
            txt(ax, c + 1.2, yc - 1.0, f"{n}\n{lab}", size=5.2, color=INK, ha="left")
    # the readout reads BOTH layers: layer 2 straight in, layer 1 by an arrow passing under layer 2
    di.read_arrow(ax, (cx[2] + 0.8, yc), (cx[3] - 0.8, yc), color=LSNN, lw=0.7)
    yb = yc + max(hs[1], hs[2]) / 2 + 2.0              # under the layer-size labels
    ax.plot([cx[1], cx[1], cx[3]], [yc + hs[1] / 2, yb, yb], color=LSNN, lw=0.7, zorder=6, solid_joinstyle="round")
    di.read_arrow(ax, (cx[3], yb), (cx[3], yc + hs[3] / 2), color=LSNN, lw=0.7)


def graded_cells(ax, x, y, w, h, seed=0, nx=34, ny=6):
    """The speech features as the same grid of input lines, each cell shaded by its value."""
    rng = np.random.default_rng(seed)
    v = np.clip(rng.normal(0.35, 0.28, (ny, nx)), 0, 1)
    dx, dy = w / nx, h / ny
    for j in range(ny):
        for i in range(nx):
            ax.add_patch(Rectangle((x + i * dx + 0.12, y + j * dy + 0.12), dx - 0.24, dy - 0.24, fc=LSNN, ec="none",
                                   alpha=0.08 + 0.85 * v[j, i], zorder=4))


def mem_line(ax, x, y, w, reach=1.3, shade=None, word=None, ahead=None):
    """The time axis (s, relative to the output) with the span of the synaptic filters (fading bar to `reach`), and
    the task's own timescale: the M1 lead (shade), a word (bracket) or the look-ahead (grey, after 0)."""
    f = lambda t: x + w * (t - T0) / (T1 - T0)
    ax.plot([f(T0), f(T1)], [y, y], color=FAINT, lw=0.6, zorder=3)
    for t, s in ((-1.2, "−1.2 s"), (-0.8, "−0.8"), (-0.4, "−0.4"), (0.0, "0")):
        ax.plot([f(t)] * 2, [y, y + 0.7], color=FAINT, lw=0.5, zorder=3)
        txt(ax, f(t), y + 1.0, s, size=4.8, color=MUTED, ha="center")
    ax.plot([f(0)] * 2, [y - 3.4, y + 0.7], color=INK, lw=0.7, zorder=4)
    n = 40
    for k in range(n):
        tt = -reach * k / n
        ax.add_patch(Rectangle((f(tt - reach / n), y - 1.9), w * (reach / n) / (T1 - T0), 1.3, fc=LSNN, ec="none",
                               alpha=0.65 * (1 - k / n) + 0.08, zorder=3))
    txt(ax, f(-reach) - (0.6 if reach < 0.5 else 0), y - (1.2 if reach < 0.5 else 2.3),
        f"filters to {'1.3 s' if reach > 1 else f'{reach * 1000:.0f} ms'}", size=4.7, color=MUTED,
        va="center" if reach < 0.5 else "bottom", ha="right" if reach < 0.5 else "left")
    if ahead:
        ax.add_patch(Rectangle((f(0), y - 1.9), f(ahead) - f(0), 1.3, fc="#e3e6ec", ec="none", zorder=2))
        txt(ax, f(ahead), y - 2.3, "look-ahead", size=4.7, color=MUTED, ha="right", va="bottom")
    if shade:
        a, b, lab = shade
        ax.add_patch(Rectangle((f(a), y - 3.4), f(b) - f(a), 1.3, fc="#e3e6ec", ec="none", zorder=2))
        txt(ax, (f(a) + f(b)) / 2, y - 3.6, lab, size=4.7, color=MUTED, ha="center", va="bottom")
    if word:
        ax.plot([f(-word), f(-word), f(0)], [y - 3.0, y - 3.4, y - 3.4], color=MUTED, lw=0.6, zorder=4)
        txt(ax, f(-word / 2), y - 3.6, "example word duration", size=4.7, color=MUTED, ha="center", va="bottom")


def badge(ax, x, y, n):
    """A numbered marker: light grey disc, the number inside."""
    ax.add_patch(plt.Circle((x, y), 0.95, fc="#e3e6ec", ec="none", zorder=9))
    ax.text(x, y + 0.05, str(n), fontsize=4.6, fontweight="bold", color=INK, ha="center", va="center", zorder=10)


def notes(ax, x, y, items, dy=2.4):
    """Brief notes, one per line, each after its numbered marker."""
    for k, s in enumerate(items):
        badge(ax, x + 1.0, y + k * dy, k + 1)
        txt(ax, x + 2.5, y + k * dy, s, size=5.1, va="center")


def input_panel(ax, x, y0, c, i):
    """The input as a panel with axes: lines (y, rotated label) against time (x, one step bracketed). A task that scales
    its input per day shows two days side by side, each with its own factor above it (audio: a scale s, each day's
    spread; speech: a learned gain g), and the time axis broken between them."""
    gx0, gx1 = x + 5.0, x + CW - 2.5                   # the panel, right of the rotated line label
    top, ht = y0 + 2.2, 8.3                            # 8 lines: the axis label fits on one line
    blocks = [(gx0, gx1)] if not c["days"] else [(gx0, (gx0 + gx1) / 2 - 0.7), ((gx0 + gx1) / 2 + 0.7, gx1)]
    for k, (a, b) in enumerate(blocks):
        nx = int(round(34 * (b - a) / 28.0))
        if c["inp"] == "graded":
            graded_cells(ax, a, top, b - a, ht, seed=20 + i + 7 * k, nx=nx, ny=8)
        else:
            raster(ax, a, top, b - a, ht, 0.062 if c["inp"] == "binary" else 0.10, seed=10 + i + 7 * k, color=LSNN,
                   nx=nx, ny=8)
        if c["days"]:
            word, sym = c["days"]
            txt(ax, (a + b) / 2, top - 0.35, rf"day {k + 1} · {word} $\mathregular{{{sym}_{k + 1}}}$", size=4.7,
                color=LSNN_D, ha="center", va="bottom")
    ya = top + ht + 0.6                                 # time axis
    for k, (a, b) in enumerate(blocks):
        ax.plot([a, b], [ya, ya], color=FAINT, lw=0.5, zorder=4)
    if c["days"]:                                       # axis break between the days
        m = (gx0 + gx1) / 2
        for dx in (-0.45, 0.25):
            ax.plot([m + dx, m + dx + 0.4], [ya + 0.5, ya - 0.5], color=FAINT, lw=0.5, zorder=4)
    di.arr(ax, (gx1 - 0.1, ya), (gx1 + 1.4, ya), color=FAINT, lw=0.5, head=1.2)
    cw = (blocks[0][1] - blocks[0][0]) / int(round(34 * (blocks[0][1] - blocks[0][0]) / 28.0))
    ax.plot([gx0, gx0, gx0 + cw, gx0 + cw], [ya + 0.3, ya + 0.75, ya + 0.75, ya + 0.3], color=INK, lw=0.5, zorder=5)
    txt(ax, gx0 + cw + 0.6, ya + 0.25, f"{c['step']} step", size=4.6, color=INK, va="top")
    txt(ax, gx1 + 1.4, ya + 0.25, "time", size=4.6, color=MUTED, ha="right", va="top")
    ax.plot([gx0 - 0.6] * 2, [top, top + ht], color=FAINT, lw=0.5, zorder=4)            # line axis
    di.fitted_label(ax, gx0 - 1.2, top + ht / 2, c["ylab"], ht)


def core_box(ax, x, y, w, h):
    """The four mechanisms every task shares."""
    box(ax, x, y, w, h, "white", ec=LSNN, lw=0.7, r=1.8, z=2)
    heads = ["recurrent layer", "90:10 adaptive to fixed threshold", "adaptive threshold", "synaptic filters"]
    pw = (w - 6) / 4
    gh = h - 7.2
    # each drawing's width (mm), then equal gaps between them across the box
    widths = [31.0, gh + 3.4 + 6.5, pw * 0.62, pw * 0.62]
    widths = [max(wd, 1.02 * len(hd)) for wd, hd in zip(widths, heads)]   # a heading's width (~1 mm per character)
    gap = (w - 6 - sum(widths)) / (len(widths) - 1)
    lefts = [x + 3 + sum(widths[:k]) + k * gap for k in range(len(widths))]
    for k, head in enumerate(heads):
        px = lefts[k]
        txt(ax, px, y + 1.8, head, size=5.6, weight="bold", color=LSNN_D)
        gx, gy, gh = px + 0.5, y + 5.6, h - 7.2
        if k == 0:
            di.recurrence_fan(ax, gx, gy - 0.6, widths[0] - 6.0, gh + 1.0)   # one layer: in, the fan back, out
        elif k == 1:
            di.alif_grid(ax, gx, gy, gh, gh)
            ax.add_patch(plt.Circle((gx + gh + 2.2, gy + 2.0), 0.6, fc=LSNN, ec=LSNN, lw=0.5, zorder=8))
            txt(ax, gx + gh + 3.4, gy + 2.0, "adaptive", size=4.6, color=INK, va="center")
            ax.add_patch(plt.Circle((gx + gh + 2.2, gy + 4.6), 0.6, fc="white", ec=di.PLAIN, lw=0.5, zorder=8))
            txt(ax, gx + gh + 3.4, gy + 4.6, "fixed", size=4.6, color=INK, va="center")
        elif k == 2:
            di.threshold_trace(ax, gx, gy + 0.6, pw * 0.62, gh - 2.2)
            txt(ax, gx + pw * 0.62, gy + gh * 0.36, "500 ms", size=4.2, color=LSNN_D, ha="right", va="bottom")
        else:
            di.filter_kernels(ax, gx, gy + 0.6, pw * 0.62, gh - 2.2)
            txt(ax, gx + 2.2, gy + gh - 4.4, "20 ms", size=4.2, color=LSNN_D, va="bottom")
            txt(ax, gx + pw * 0.62, gy + gh * 0.36, "1.3 s", size=4.2, color=LSNN_D, ha="right", va="bottom")


COLS = [
    dict(name="Motor (I, II)", inp="binary", ylab="96 channels", step="4 ms", days=None, topo=(96, [256, 256], 2, "velocity"),
         mem=dict(reach=1.3, shade=(-0.20, -0.12, "M1 lead")),
         out="velocity", stages=2, rnotes=["both layers, 2 EMA stages", "velocity (x, y)"],
         train="loso", tnotes=["pre-train on the other sessions", "fine-tune on this session"]),
    dict(name="Audio", inp="sparse", ylab="96 channels", step="4 ms", days=("scale", "s"), topo=(96, [256, 256], 128, "bands"),
         mem=dict(reach=0.3, ahead=0.32),
         out="spectrum", stages=1, rnotes=["both layers, 1 EMA stage", "128 mel bands"],
         train="noise", tnotes=["input noise and offset", "dropout", "loss: spectrum and its frame-to-frame change"]),
    dict(name="Speech", inp="graded", ylab="256 features", step="20 ms", days=("gain", "g"), topo=(256, [1024, 1024], 41, "classes"),
         mem=dict(reach=1.3, word=0.5),
         out="phonemes", stages=1, rnotes=["both layers, 1 EMA stage", "41 phoneme classes"],
         train="noise", tnotes=["input noise and offset", "dropout", "loss: CTC"]),
]


def main():
    style.apply()
    plt.rcParams["font.sans-serif"] = ["Arial", "Arial Unicode MS", "DejaVu Sans"]
    fig = plt.figure(figsize=(W * style.MM, H * style.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    sy = 1.0
    cy, ch = sy + 1.5, 22.0
    rows, y = {}, cy + ch + 11.0
    for k, h in (("in", 14.6), ("net", 17.0), ("mem", 9.0), ("read", 12.5), ("train", 15.5)):
        rows[k] = (y, h)
        y += h + 1.6
    sh = y + 0.4 - sy
    box(ax, 0.5, sy, W - 1.0, sh, LSNN_T, ec=LSNN_T, r=2.5, z=0)
    txt(ax, 1.2, cy + 0.8, "LSNN", size=8.2, weight="bold", color=LSNN)
    core_box(ax, GUT, cy, W - GUT - 1.5, ch)
    for k, a in {"in": "Input", "net": "Network", "mem": "Memory", "read": "Readout", "train": "Training"}.items():
        txt(ax, 1.2, rows[k][0] + 0.2, a, size=6.0, weight="bold")
    top, bot = rows["in"][0] - 7.0, rows["train"][0] + rows["train"][1] + 1.0
    for i, c in enumerate(COLS):
        x = X(i)
        arrow(ax, x + CW / 2, cy + ch, x + CW / 2, top - 0.3, color=LSNN)
        box(ax, x, top, CW, bot - top, CARD, ec=CARD_E, lw=0.5, r=1.6, z=1)
        txt(ax, x + 2.0, top + 1.6, c["name"], size=7.0, weight="bold")
        for k in ("net", "mem", "read", "train"):
            ax.plot([x + 2.0, x + CW - 2.0], [rows[k][0] - 1.0] * 2, color="#eceef2", lw=0.5, zorder=2)
        input_panel(ax, x, rows["in"][0], c, i)
        y0, h0 = rows["net"]
        topology(ax, x + (CW - 28.0 - 8.0) / 2, y0 - 1.0, 28, h0, *c["topo"])    # centred, with the output label
        y0 = rows["mem"][0]
        mem_line(ax, x + 2.0, y0 + 4.6, CW - 4.0, **c["mem"])
        y0 = rows["read"][0]
        xe = di.trace_readout(ax, x + 3.2, y0, 17.0, 7.5, stages=c["stages"])
        badge(ax, x + 1.6, y0 + 3.8, 1)                 # both layers' traces
        di.arr(ax, (xe + 0.8, y0 + 3.8), (xe + 3.4, y0 + 3.8))
        txt(ax, xe + 2.1, y0 + 3.0, "Σ", size=5.0, color=MUTED, ha="center", va="bottom")

        badge(ax, xe + 5.0, y0 + 3.8, 2)                # what is decoded
        ox, ow = xe + 6.4, CW - (xe + 6.4 - x) - 2.0
        if c["out"] == "velocity":
            tt = np.linspace(0, 1, 60)
            v = 0.6 * np.sin(2 * np.pi * 1.2 * tt) + 0.3 * np.sin(2 * np.pi * 2.6 * tt + 1)
            ax.plot(ox + ow * tt, y0 + 3.8 - 2.6 * v, color=INK, lw=0.9, zorder=8)
        elif c["out"] == "spectrum":
            di.spectrogram(ax, ox, y0 + 0.4, ow, 7.0)
        else:
            di.phoneme_scores(ax, ox, y0, ow, 9.0)
        di.numbered_notes(ax, [(x + 2.0, c["rnotes"][0]), (ox - 1.0, c["rnotes"][1])], y0 + 10.4)
        y0 = rows["train"][0]
        if c["train"] == "loso":
            xx = di.loso(ax, x + 2.0, y0, CW - 4.0, 7.0, labels=False)
            badge(ax, xx + 8.1, y0 + 1.5, 1)               # pre-train: the arrow from the other sessions
            badge(ax, xx + 16.6 + 2.4 + 1.8, y0 + 3.0, 2)  # fine-tune: this session
        else:
            di.noise_dropout(ax, x + 2.0, y0, CW - 4.0, 7.0)
            badge(ax, x + 2.0 + 12.4, y0 + 2.6, 1)         # input noise
            badge(ax, x + 2.0 + 15 + 8.6, y0 + 3.1, 2)     # dropout
        notes(ax, x + 2.0, y0 + 8.0, c["tnotes"])
    Hn = sy + sh + 1.5
    fig.set_size_inches(W * style.MM, Hn * style.MM)
    ax.set_ylim(Hn, 0)
    print("layout bottom (mm):", round(Hn, 1))
    style.save(fig, HERE / "figures" / "fig_lsnn_design")


if __name__ == "__main__":
    main()
