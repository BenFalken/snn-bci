"""
The final results, four figures, each with one panel per experiment (Motor I, Motor II, Audio, Speech) and every
decoder of that experiment:

    fig_results_fidelity           each decoder in the experiment's own metric, one dot per session (motor), held-out
                                   word (audio, the paper's mel-band correlation) or test sentence (speech, greedy
                                   phoneme error); the Speck SNN on the chip, its software median as a hollow diamond
    fig_results_latency            compute time per output against the time between outputs (one laptop CPU thread;
                                   the Speck SNN: the chip loop plus the host)
    fig_results_energy             ESTIMATED energy per output from operation counts (45 nm: 4.6 pJ per
                                   multiply-add (MAC), 0.9 pJ per add (ACC), 5 pJ per on-chip memory access): every
                                   decoder under one rule; the Speck SNN's ACCs on the chip plus its host's MACs
    fig_results_energy_measured    auxiliary: MEASURED energy per output on the laptop (CPU decoders by RAPL, idle
                                   subtracted; the Speck SNN as the chip's own power monitor (solid) plus its host's
                                   share by RAPL (hatched))

The final models: motor's Speck SNNs as deployed (Jenkins with its readout refitted in software), audio's P5 with its
readout refitted, speech's V2 (two networks on one chip) with its readout refitted.

    python collect_four.py && python collect_final.py && python collect_speck_ops.py && python fig_results.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_final
import fig_four
import fig_tradeoff
import style
from fig_final import HERE

TITLE = {"motor1": "Motor (I): monkeys I and L", "motor2": "Motor (II): monkey J",
         "audio": "Audio: heard words", "speech": "Speech: attempted speech"}


# each experiment's reference: the best decoder of the paper it comes from (motor (II) has none of its own: its
# reference set is motor (I)'s), marked in every figure
AEGRU = False   # 2026-11-29: the re-implemented AE-GRU is in the supplement (NeuroBench table), not in the main figure
SOTA = {"motor1": "qrnn", "motor2": "qrnn", "audio": "lstm", "speech": "paper_rnn_lm"}   # speech: with its 5-gram
SOTA_NOTE = ("Shaded, in bold: each experiment's reference, the best decoder of the paper it comes from (QRNN, Ahmadi et "
             "al. 2021; LSTM, Heelan et al. 2019; RNN, Willett et al. 2023). Motor (II) uses the Motor (I) reference.")


def mark_sota(ax, exp):
    """Shade the reference decoder's column (vertical layouts) or bar (horizontal) and label it in bold as the
    reference (drawn as its own text: matplotlib rebuilds tick labels at draw time and drops their weight)."""
    d = SOTA[exp]
    names = {style.SHORT[d], style.SHORT[d].replace("\n", " "), style.LABEL[d]}
    if d.endswith("_lm"):                                   # cost panels show the decoder without its 5-gram
        b = d.removesuffix("_lm")
        names |= {style.SHORT[b], style.SHORT[b].replace("\n", " "), style.LABEL[b]}
    for axis, span, vertical in ((ax.xaxis, ax.axvspan, True), (ax.yaxis, ax.axhspan, False)):
        labs = axis.get_ticklabels()
        texts = [t.get_text() for t in labs]
        hit = [k for k, t in enumerate(texts) if t in names]
        if not hit:
            continue
        k = hit[0]
        locs = list(axis.get_ticklocs())
        loc, size = locs[k], labs[k].get_fontsize()
        span(loc - 0.42, loc + 0.42, color="#eceef3", zorder=0, lw=0)
        one = texts[k].replace("\n", " ")
        if vertical and len(one) > 10:                    # e.g. "Paper RNN + 5-gram": keep its own two lines
            label = texts[k] + "\nreference"
        else:
            label = one + ("\nreference" if vertical else " (reference)")
        texts[k] = ""
        axis.set_ticks(locs)
        axis.set_ticklabels(texts)
        tick = axis.get_major_ticks()[k]
        off = tick.get_tick_padding() + tick.get_pad()
        if vertical:
            ax.annotate(label, xy=(loc, 0), xycoords=("data", "axes fraction"), xytext=(0, -off),
                        textcoords="offset points", ha="center", va="top", fontsize=size, fontweight="bold",
                        color=style.INK, annotation_clip=False)
        else:
            ax.annotate(label, xy=(0, loc), xycoords=("axes fraction", "data"), xytext=(-off, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=size, fontweight="bold",
                        color=style.INK, annotation_clip=False)
        return


def grid(name, draw, data, h=150):
    style.apply()
    fig = plt.figure(figsize=(style.DOUBLE, h * style.MM))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.42)
    for k, exp in enumerate(fig_four.EXPS):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        draw(ax, exp, data)
        mark_sota(ax, exp)
        ax.set_title(TITLE[exp], loc="left", pad=8)
        style.panel_label(ax, "abcd"[k], x=-0.2)
    style.save(fig, HERE / "figures" / name)
    print(f"wrote figures/{name}.{{pdf,svg,png}}")


def estimate_panel(ax, exp, _):
    t = fig_tradeoff.table(exp)
    t = t.dropna(subset=["estimate"]).sort_values("estimate")
    y = np.arange(len(t))
    for i, r in enumerate(t.itertuples()):
        c = style.COLOR[r.decoder]
        ax.barh(i, r.estimate, color=c, height=0.62, alpha=1.0 if r.decoder in style.HIGHLIGHT else 0.85)
        v = r.estimate
        lab = f"{v:,.0f} µJ" if v >= 100 else f"{v:.3g} µJ"
        ax.text(v * 1.25, i, lab, va="center", fontsize=5.6, color=style.INK)
    ax.set_yticks(y)
    ax.set_yticklabels([style.SHORT[d].replace("\n", " ") for d in t.decoder], fontsize=6.2)   # as the other figures
    ax.set_xscale("log")
    lo, hi = t.estimate.min(), t.estimate.max()
    ax.set_xlim(lo / 3, hi * 12)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    iv = t.interval_ms.iloc[0]
    ax.set_xlabel(f"estimated energy per output (µJ), one output every {iv:g} ms")


def latency_split(ax, exp, eff, big=False):
    """Time per output as a share of the time between outputs (dashed: real time). CPU decoders: their compute time.
    The Speck SNN: solid, the chip loop at the shortest wait that loses no spikes (an upper bound on the chip's own
    time, Python overhead included) plus the host's buffering and readout; hatched, the rest of the time measured with
    the 3 ms wait per chip step that the fidelity runs used (the lab loop's wait for the devkit's interface)."""
    decs, rows = fig_final.SETS[exp][0], fig_final.SETS[exp][6]
    e = eff[eff.experiment == rows].set_index("decoder").reindex(decs)
    iv = e.interval_ms.dropna().iloc[0]
    fs = 5.5
    for i, d in enumerate(decs):
        v = e.loc[d, "latency_ms"]
        if d == "speck":
            solid = (e.loc[d, "chip_ms_fastest"] + e.loc[d, "host_ms"]) / iv
            ax.barh(i, solid, 0.66, color=style.COLOR[d], zorder=3)
            ax.barh(i, v / iv - solid, 0.66, left=solid, facecolor="white", edgecolor=style.COLOR[d], hatch="////",
                    lw=0.5, zorder=3)
            lab = f"≤ {solid * iv:.2g} ms; {v:.2g} ms with waits"
        else:
            ax.barh(i, v / iv, 0.66, color=style.COLOR[d], zorder=3)
            lab = f"{v:.2g} ms" if v >= 0.01 else f"{v * 1e3:.2g} µs"
        share = v / iv
        inside = share > 0.75 and d != "speck"
        ax.text(share - 0.02 if inside else share + 0.02, i, lab, va="center", ha="right" if inside else "left",
                fontsize=fs, color="white" if inside else style.INK, zorder=5,
                bbox=None if inside else dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    ax.axvline(1, color=style.MUTED, ls="--", lw=0.7)
    ax.set_xlim(0, 1.45)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_yticks(range(len(decs)))
    ax.set_yticklabels([style.SHORT[d].replace("\n", " ") for d in decs])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("time per output / time between outputs")


def latency_log(ax, exp, eff, big=False):
    """Each decoder's processing time per output, log scale. CPU decoders: their compute time (median, one laptop CPU
    thread). The Speck SNN: the host's measured share (buffering and readout) plus the chip's own time estimated from
    Speck's published latency and throughput (tick: the chip's part); the devkit's USB delivery and the lab loop's waits
    are not processing and are reported apart (Supplementary Note 10)."""
    decs, rows = fig_final.SETS[exp][0], fig_final.SETS[exp][6]
    e = eff[eff.experiment == rows].set_index("decoder").reindex(decs)
    fs = 5.5
    for i, d in enumerate(decs):
        v = e.loc[d, "processing_ms"] if d == "speck" else e.loc[d, "latency_ms"]
        ax.barh(i, v, 0.66, color=style.COLOR[d], zorder=3, left=1e-4)
        lab = f"{v:.2g} ms" if v >= 0.01 else f"{v * 1e3:.2g} µs"
        if d == "speck":
            c = e.loc[d, "chip_est_ms"]
            ax.plot([c, c], [i - 0.33, i + 0.33], color=style.INK, lw=0.8, zorder=4)
            lab += f" (chip ≈ {c * 1e3:.0f} µs)"
        ax.text(v * 1.25, i, lab, va="center", ha="left", fontsize=fs, color=style.INK, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 60)
    ax.set_yticks(range(len(decs)))
    ax.set_yticklabels([style.SHORT[d].replace("\n", " ") for d in decs])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, which="major")
    ax.set_xlabel("processing time per output (ms, log scale)")


def main():
    fid = pd.read_csv(HERE / "data" / "four_fidelity.csv")
    eff = pd.read_csv(HERE / "data" / "final_efficiency.csv")
    for exp in fig_four.EXPS:
        fig_four.use(exp, fid, combined=False)

    def with_use(fn, data):
        def draw(ax, exp, _):
            fig_four.use(exp, fid, combined=False)
            # cost panels: the decoders themselves (speech's 5-gram, a host-side beam search, is not timed or counted)
            decs = list(dict.fromkeys(d.removesuffix("_lm") for d in fig_final.SETS[exp][0]))
            if data is not None:                                    # only decoders that were benchmarked
                have = set(data[data.experiment == fig_four.SPEC[exp][6]].decoder)
                decs = [d for d in decs if d in have]
            fig_final.SETS[exp] = (decs,) + tuple(fig_final.SETS[exp][1:])
            fn(ax, exp, data, False)
        return draw
    def fidelity_with_aegru(ax, exp, _):
        fig_four.use(exp, fid, combined=False)
        if AEGRU and exp == "motor1" and (fid.decoder == "aegru").any():      # the re-implemented state of the art: a reference
            decs = [d for d in fig_final.SETS[exp][0] if d != "aegru"] + ["aegru"]   # too, but set apart (no code)
            fig_final.SETS[exp] = (decs,) + tuple(fig_final.SETS[exp][1:])
        # phoneme error above 1 (one Wiener filter sentence, 1.1) is drawn at the edge, 1.0, so every panel has one scale
        shown = fid.assign(value=np.where(fid.metric == "per", np.minimum(fid.value, 1.0), fid.value))
        shown = shown[shown.decoder != "speck_float"]       # Speck on the chip only: no software-model diamond (2026-11-29)
        fig_final.fidelity(ax, exp, shown, False)
        # one scale for every panel (2026-11-29): correlations on 0-1, phoneme error on 0-1 (flipped, lower is better),
        # the same 0.2 ticks, so differences read the same in every task
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        if fig_final.SETS[exp][3]:
            ax.set_ylim(-0.02, 1.0)
        else:
            ax.set_ylim(1.0, -0.02)
    grid("fig_results_fidelity", fidelity_with_aegru, fid, h=150)
    grid("fig_results_latency", with_use(latency_log, eff), eff, h=140)
    import fig_energy_accuracy                    # the energy figure: accuracy against estimated energy (2026-12-03)
    fig_energy_accuracy.main()
    grid("fig_results_energy_measured", with_use(fig_final.energy, eff), eff, h=140)


if __name__ == "__main__":
    main()
