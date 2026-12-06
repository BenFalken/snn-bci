"""
Estimated energy per output against accuracy, one panel per task (replaces the bar chart of fig_results_energy;
2026-12-03). Each decoder is a circle at (energy, accuracy), its area growing with its parameter count.

Energy: operation counts per output at 45 nm (Horowitz 2014; collect_efficiency.energy_uj: 4.6 pJ per multiply-add
with 4 memory accesses, 0.9 pJ per add with 3, 5 pJ per access), the formulas in the Methods. Counts, by source:

    Motor (I)   final_v3 indy + loco (45 sessions, the validation-selected decoders): each session's op_estimate per
                sample (WF, LSTM, QRNN, LSNN), averaged; the Kalman filter at its steady state (n^2 + 2Cn, n = 6)
    Motor (II)  final_v3 jenkins_m1 (4 sessions), the same way
    audio       data/efficiency.csv (KF, WF, GRU, LSTM over the 17-frame window), data/fine_ops.csv (the final 4 ms LSNN
                and Speck SNN, spikes counted on the test stream)
    speech      data/efficiency.csv (LSTM, the paper's RNN, the final LSNN); the Kalman filter x <- M x + K z
                (n^2 + Cn, n = 41, C = 256) and the 640 ms Wiener filter (32 x 256 x 41) from their sizes
    Speck SNN   data/speck_ops.csv (collect_speck_ops.py: chip adds + host multiply-adds)

Accuracy: data/four_fidelity.csv, the median of each decoder in the task's metric as in the fidelity figure (velocity
correlation; mel-band correlation; phoneme error with the 5-gram, lower drawn higher).

    python3 fig_energy_accuracy.py      -> data/energy_estimates.csv, figures/fig_results_energy.{pdf,svg,png}
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style
from collect_efficiency import energy_uj
from repo_paths import WORKSPACE

HERE = Path(__file__).parent
V3 = WORKSPACE / "final_v3"
EXPS = [("motor1", "Motor (I): monkeys I and L", "cc", "velocity correlation"),
        ("motor2", "Motor (II): monkey J", "cc", "velocity correlation"),
        ("audio", "Audio: heard words", "band_r", "mel-band correlation"),
        ("speech", "Speech: attempted speech", "per", "phoneme error (5-gram)")]   # titles as in fig_results
ORDER = {"motor1": ["kf", "wf", "lstm", "qrnn", "lsnn", "speck"], "motor2": ["kf", "wf", "lstm", "qrnn", "lsnn", "speck"],
         "audio": ["kf", "wf", "gru", "lstm", "lsnn", "speck"], "speech": ["kf", "wf", "lstm", "paper_rnn", "lsnn", "speck"]}
# parameters as deployed (counted from the trained sizes; the Speck SNN: chip weights + host readout)
PARAMS = {
    "motor1": {"kf": 9864, "wf": 2882, "lstm": 238802, "qrnn": 232402, "lsnn": 222726,
               "speck": 384 * 128 + 128 * 256 + 256 * 256 + 256 * 36 + 36 * 2 + 2},
    "audio": {"kf": 54272, "wf": 209024, "gru": 3577984, "lstm": 4726912, "lsnn": 287488,
              "speck": 432 * 128 + 128 * 256 + 256 * 256 + 256 * 128 + 128},
    "speech": {"kf": 41 * 41 + 41 * 256, "wf": 32 * 256 * 41 + 41, "lstm": 5293097, "paper_rnn": 53550121,
               "lsnn": 3498834,
               "speck": 2 * (512 * 128 + 128 * 256 + 256 * 64) + 256 * 64 + 64 * 256 + 256 * 64 + 1280 * 5 * 41 + 41},
}
PARAMS["motor2"] = PARAMS["motor1"]                 # monkey J's M1 array: the same 96-channel architectures
# label offsets (points, up = negative on a normal axis) where two decoders sit close
NUDGE = {("motor1", "qrnn"): 3, ("motor1", "lstm"): -3, ("motor2", "qrnn"): 3, ("motor2", "lstm"): -3,
         ("speech", "paper_rnn"): 6, ("speech", "lstm"): -7, ("audio", "lstm"): 3, ("audio", "gru"): -3}
# the LSNN's model steps per output and neurons: motor 1 step of 2 x 256, audio 10 of 2 x 256, speech 4 of 2 x 1,024
LSNN_STEPS = {"motor1": (1, 512), "motor2": (1, 512), "audio": (10, 512), "speech": (4, 2048)}
FID_KEY = {"speech": {"kf": "kf_lm", "wf": "wf_lm", "lstm": "lstm_lm", "paper_rnn": "paper_rnn_lm", "lsnn": "lsnn_lm",
                      "speck": "speck_lm"}}


def motor_counts(subjects):
    """Mean per-output (macs, accs) over the sessions of final_v3's op estimates."""
    out = {}
    for dec, key in (("wf", "wf"), ("lstm", "lstm"), ("qrnn", "qrnn"), ("lsnn", "snn")):
        v = [s[key]["op_estimate"]["per_sample"] for sj in subjects
             for s in json.load(open(V3 / sj / "combined_metrics.json")).values() if key in s]
        out[dec] = (np.mean([x["effective_macs"] for x in v]), np.mean([x["effective_accs"] for x in v]), len(v))
    out["kf"] = (6 ** 2 + 2 * 96 * 6, 0.0, 0)          # steady state, 6 states, 96 channels
    return out


def counts():
    eff = pd.read_csv(HERE / "data" / "efficiency.csv").set_index(["experiment", "decoder"])
    fine = pd.read_csv(HERE / "data" / "fine_ops.csv").set_index("decoder")
    ops = pd.read_csv(HERE / "data" / "speck_ops.csv").set_index("experiment")
    rows = []
    for exp, subj in (("motor1", ["indy", "loco"]), ("motor2", ["jenkins_m1"])):
        for d, (m, a, n) in motor_counts(subj).items():
            rows.append(dict(experiment=exp, decoder=d, macs=m, accs=a, source=f"final_v3 {'+'.join(subj)} ({n})"))
        r = ops.loc["motor" if exp == "motor1" else "motor2"]
        rows.append(dict(experiment=exp, decoder="speck", macs=r.macs, accs=r.accs, source="speck_ops.csv"))
    for d in ("kf", "wf", "gru", "lstm"):
        r = eff.loc[("audio", d)]
        rows.append(dict(experiment="audio", decoder=d, macs=r.macs, accs=r.accs, source="efficiency.csv"))
    for d in ("lsnn", "speck"):
        rows.append(dict(experiment="audio", decoder=d, macs=fine.loc[d, "macs"], accs=fine.loc[d, "accs"],
                         source="fine_ops.csv"))
    rows.append(dict(experiment="speech", decoder="kf", macs=41 ** 2 + 41 * 256, accs=0.0, source="size"))
    rows.append(dict(experiment="speech", decoder="wf", macs=32 * 256 * 41, accs=0.0, source="size"))
    for d in ("lstm", "paper_rnn", "lsnn"):
        r = eff.loc[("speech", d)]
        rows.append(dict(experiment="speech", decoder=d, macs=r.macs, accs=r.accs, source="efficiency.csv"))
    r = ops.loc["speech"]
    rows.append(dict(experiment="speech", decoder="speck", macs=r.macs, accs=r.accs, source="speck_ops.csv"))
    t = pd.DataFrame(rows)
    # every LSNN counter (motor: model_bmi_lsnn count_ops; audio: collect_fine_ops; speech: snnDecoder's) charged the
    # synaptic filter one multiply-add per neuron per step and left the membrane's integration out (as an uncharged
    # 'elementwise' op). The filter i <- a i + (1 - a) x takes two multiply-adds, and v <- v + i one add: add the
    # missing multiply-add and add, per neuron per step (2026-12-04)
    for e, (K, U) in LSNN_STEPS.items():
        m = (t.experiment == e) & (t.decoder == "lsnn")
        t.loc[m, "macs"] += K * U
        t.loc[m, "accs"] += K * U
        t.loc[m, "source"] += " + neuron updates"
    t["energy_uj"] = [energy_uj(m, a) for m, a in zip(t.macs, t.accs)]
    t["params"] = [PARAMS[e][d] for e, d in zip(t.experiment, t.decoder)]
    fid = pd.read_csv(HERE / "data" / "four_fidelity.csv")
    acc = []
    for e, d in zip(t.experiment, t.decoder):
        metric = dict((x[0], x[2]) for x in EXPS)[e]
        k = FID_KEY.get(e, {}).get(d, d)
        acc.append(fid[(fid.experiment == e) & (fid.metric == metric) & (fid.decoder == k)].value.median())
    t["accuracy"] = acc
    return t


def area(p):
    """Marker area (pt^2), growing with the square root of the parameter count: the counts span 1,000 to 54 million,
    so an area in direct proportion would leave the linear filters invisible."""
    return max(6.0, 1.5 * np.sqrt(p / 1e3))


def main():
    t = counts()
    t.to_csv(HERE / "data" / "energy_estimates.csv", index=False)
    style.apply()
    fig, axs = plt.subplots(1, 4, figsize=(183 * style.MM, 66 * style.MM))
    for k, (ax, (exp, title, _, ylab)) in enumerate(zip(axs, EXPS)):
        style.panel_label(ax, "abcd"[k], x=-0.3, y=1.04)
        s = t[t.experiment == exp].set_index("decoder").loc[ORDER[exp]]
        for d, r in s.iterrows():
            hl = d in style.HIGHLIGHT
            ax.scatter(r.energy_uj, r.accuracy, s=area(r.params), color=style.COLOR[d], alpha=0.85 if hl else 0.6,
                       edgecolor="white", lw=0.6, zorder=4 if hl else 3)
            ax.annotate(style.SHORT[d].replace("\n", " "), (r.energy_uj, r.accuracy),
                        xytext=(0.62 * np.sqrt(area(r.params)) + 1.5, NUDGE.get((exp, d), 0)),
                        textcoords="offset points", ha="left", va="center", fontsize=5.4, color=style.INK)
        ax.set_xscale("log")
        lo, hi = s.energy_uj.min(), s.energy_uj.max()
        ax.set_xlim(lo / 4, hi * 40)
        ya, yb = s.accuracy.min(), s.accuracy.max()
        pad = (yb - ya) * 0.28
        ax.set_ylim(ya - pad * 1.4, yb + pad)
        if exp == "speech":
            ax.invert_yaxis()
        ax.set_title(title, fontsize=7.2, loc="left", fontweight="bold")
        ax.set_ylabel(ylab, fontsize=6.2)
        ax.set_xlabel("energy per output (µJ, estimated)", fontsize=6.2)
        ax.tick_params(labelsize=5.8)
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
    for p, lab in ((1e4, "10K"), (1e6, "1M"), (1e7, "10M")):
        axs[-1].scatter([], [], s=area(p), color="#c9ccd3", label=lab)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.08, 1, 1))
    fig.legend(title="circle area: parameters", loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3,
               frameon=False, fontsize=5.8, title_fontsize=5.8, columnspacing=2.5, handletextpad=0.6, borderpad=0.8)
    style.save(fig, HERE / "figures" / "fig_results_energy")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
