"""
Supplementary figure (2026-12-03, proof of concept): how each decoder's compute grows with the number of input channels,
from today's 96 to 2,048, every other size held at Motor (I)'s (an output every 4 ms, velocity out).

    (a) estimated energy per output (the Methods' operation counts at 45 nm, collect_efficiency.energy_uj):
        Kalman filter, steady state (6 states)        n^2 + 2Cn
        Kalman filter, gain recomputed every step     + the C x C innovation inverse and covariance products (~C^3);
                                                      at C = 96 this reproduces spike_bmi's count (1.0076M)
        Wiener filter (15 taps)                       15 C S
        LSTM (200 units, 5-step window)               5 [4U(C + U)] + US
        QRNN (400 units, width-2 convolution, 5 steps)  5 [2 C 3U] + US
        LSNN (2 x 256)                                 c C U1 + sum U + 2A + 2S MACs, s (U + U_next + S) ACCs, with
                                                      the final Motor (I) LSNN's input density (c = nonzero inputs per
                                                      channel per step) and hidden spike counts (data/energy_estimates.csv)
        Speck SNN (128-256-256-36, 4 delays)           chip adds e C 4 U1 + the hidden spikes' adds, host readout
                                                      (data/speck_ops.csv), e the same per-channel event rate
       Spiking counts assume each channel fires as Motor (I)'s do; the hidden layers keep their size and rates.
    (b) measured compute time per output on this machine, one CPU thread (chip/latency_all.py's builders at each C);
        the Speck SNN's host share only (its chip loop is not timed here). Dashed: the 4 ms real-time budget.
    Shaded in (a): beyond 128 channels x 4 delays (512 inputs) one Speck2f core cannot hold layer 1.

    python3 fig_channel_scaling.py [--remeasure]   -> data/channel_scaling.csv, figures/fig_channel_scaling.{pdf,png}
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style
from collect_efficiency import energy_uj

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "chip"))
CH = [96, 192, 384, 768, 1024, 1536, 2048]
S, N_KF = 2, 6
DEC = ["kf", "kf_full", "wf", "lstm", "qrnn", "lsnn", "speck"]
LAB = {"kf": "KF (steady state)", "kf_full": "KF (gain recomputed)", "wf": "WF", "lstm": "LSTM", "qrnn": "QRNN",
       "lsnn": "LSNN", "speck": "Speck SNN"}


def ops(C):
    """(MACs, ACCs) per output for each decoder at C channels."""
    est = pd.read_csv(HERE / "data" / "energy_estimates.csv").set_index(["experiment", "decoder"])
    l = est.loc[("motor1", "lsnn")]
    U1, widths, A = 256, [256, 256], int(round(0.9 * 256)) * 2
    rest = sum(widths) + 2 * A + 2 * S
    c_rate = (l.macs - rest) / U1 / 96                     # nonzero inputs per channel per step
    sp = est.loc[("motor1", "speck")]
    e_rate = c_rate                                        # events per channel per delay copy per step
    sp_hidden = sp.accs - e_rate * 96 * 4 * 128            # the hidden layers' adds, kept
    n = N_KF
    return {
        "kf": (n * n + 2 * C * n, 0),
        "kf_full": (C ** 3 + 2 * n * C ** 2 + 3 * n * n * C + 3 * n ** 3 + 2 * C * n, 0),
        "wf": (15 * C * S, 0),
        "lstm": (5 * 4 * 200 * (C + 200) + 200 * S, 0),
        "qrnn": (5 * 2 * C * 3 * 400 + 400 * S, 0),
        "lsnn": (c_rate * C * U1 + rest, l.accs),
        "speck": (sp.macs, e_rate * C * 4 * 128 + sp_hidden),
    }


def measure(seconds=0.4):
    import torch
    import torch.nn as nn
    from latency_all import QRNN, kf, snn, speck_host, timeit, wf, windowed
    torch.set_num_threads(1)
    rows = []
    for C in CH:
        b = {"kf": lambda: kf(N_KF, C), "kf_full": lambda: kf(N_KF, C, full=True), "wf": lambda: wf(15 * C, S),
             "lstm": lambda: windowed(nn.LSTM(C, 200, batch_first=True), nn.Linear(200, S), 5, C),
             "qrnn": lambda: windowed(QRNN(C, 400), nn.Linear(400, S), 5, C),
             "lsnn": lambda: snn("motor_lsnn.yaml", 1, **{"n_channels": C, "readout.bias_init": 0.5})[0],
             "speck": lambda: speck_host("motor_speck.yaml", 1, **{"n_channels": C, "readout.neutral": 0.5})}
        for d, fn in b.items():
            r = timeit(fn(), seconds)
            rows.append(dict(channels=C, decoder=d, ms=r["median_ms"]))
            print(f"{C:5d} {d:8s} {r['median_ms']:.4f} ms", flush=True)
    return pd.DataFrame(rows)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--remeasure", action="store_true")
    a = pa.parse_args()
    cache = HERE / "data" / "channel_scaling_time.csv"
    tm = measure() if a.remeasure or not cache.is_file() else pd.read_csv(cache)
    tm.to_csv(cache, index=False)
    en = pd.DataFrame([dict(channels=C, decoder=d, macs=m, accs=c, energy_uj=energy_uj(m, c))
                       for C in CH for d, (m, c) in ops(C).items()])
    df = en.merge(tm, on=["channels", "decoder"])
    df.to_csv(HERE / "data" / "channel_scaling.csv", index=False)

    style.apply()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(150 * style.MM, 62 * style.MM))
    col = lambda d: style.COLOR["kf" if d == "kf_full" else d]
    for d in DEC:
        s = df[df.decoder == d]
        kw = dict(color=col(d), lw=1.3 if d in ("lsnn", "speck") else 1.0, ls="--" if d == "kf_full" else "-",
                  marker="o", ms=2.4)
        if d == "speck":                                   # dashed past one chip's layer-1 limit
            a1.plot(s.channels, s.energy_uj, label=LAB[d], **{**kw, "ls": (0, (3, 1.5))})
        else:
            a1.plot(s.channels, s.energy_uj, label=LAB[d], **kw)
        a2.plot(s.channels, s.ms, **kw)
    a1.axvspan(128, CH[-1] * 1.15, color="#f1e3bf", alpha=0.45, lw=0, zorder=0)
    a1.text(134, 6e5, "shaded: over 512 Speck inputs (128 channels\nx 4 delays), beyond one chip's layer 1",
            fontsize=5.2, color="#8a6a00", va="top", ha="left")
    a1.set_ylim(0.01, 1e6)
    a2.axhline(4.0, color=style.MUTED, ls="--", lw=0.7)
    a2.text(100, 4.4, "4 ms budget", fontsize=5.6, color=style.MUTED)
    for ax, yl, t in ((a1, "estimated energy per output (µJ)", "a"), (a2, "compute time per output (ms)", "b")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(CH, [str(c) for c in CH], fontsize=5.8)
        ax.minorticks_off()
        ax.set_xlim(85, CH[-1] * 1.15)
        ax.set_xlabel("input channels", fontsize=6.4)
        ax.set_ylabel(yl, fontsize=6.4)
        ax.tick_params(labelsize=5.8)
        ax.grid(True, lw=0.3, alpha=0.5)
        ax.set_title(t, loc="left", fontweight="bold", fontsize=7.5)
    fig.tight_layout(w_pad=2.0, rect=(0, 0.1, 1, 1))
    fig.legend(*a1.get_legend_handles_labels(), fontsize=5.6, frameon=False, loc="lower center", ncol=7,
               handlelength=2.2, bbox_to_anchor=(0.5, -0.01), columnspacing=1.2)
    style.save(fig, HERE / "figures" / "fig_channel_scaling")
    pd.set_option("display.width", 200)
    print(df.pivot(index="channels", columns="decoder", values="energy_uj").round(3).to_string())
    print(df.pivot(index="channels", columns="decoder", values="ms").round(3).to_string())


if __name__ == "__main__":
    main()
