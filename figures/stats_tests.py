"""
Paired comparisons behind the fidelity claims (Figure 6): for each pair, the per-unit difference (session, utterance
or sentence), its median, the number of units on which the first decoder is better, and a two-sided Wilcoxon
signed-rank test. Motor (II) has four sessions, too few for a test; it gets sign counts only.

    python figures/stats_tests.py   -> figures/data/stats_tests.json; the rows of Supplementary Tables S2-S4 in
                                       figures/data/stats_{motor,audio,speech}.tex (one table per task, grouped by metric)

Input: data/four_fidelity.csv (one row per unit, decoder and metric). Higher is better for cc; lower for rmse and
per, so 'better' is signed per metric. Rerun after the fidelity data are refreshed (e.g. the validation-selected
motor checkpoints).
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
LOWER_BETTER = {"rmse", "per"}
COMPARISONS = [  # (experiment, metric, group or None for all, decoder a, decoder b)
    ("motor1", "cc", None, "lsnn", "qrnn"), ("motor1", "cc", None, "lsnn", "lstm"),
    ("motor1", "cc", None, "lsnn", "aegru"),      # re-implemented from its paper, outside the shared code
    ("motor1", "cc", None, "speck", "lstm"), ("motor1", "cc", None, "speck", "wf"),
    ("motor1", "cc", None, "speck", "kf"),
    ("motor2", "cc", None, "lsnn", "qrnn"), ("motor2", "cc", None, "speck", "lstm"), ("motor2", "cc", None, "speck", "qrnn"),
    # word identification (collect_audio_intelligibility.py; per utterance, mean over seeds): MEAN difference, as most
    # utterances tie (both right or both wrong)
    ("audio", "word_id", None, "lsnn", "gru"), ("audio", "word_id", None, "speck", "gru"),
    ("audio", "word_id", None, "speck", "lsnn"), ("audio", "word_id", None, "speck", "wf"),
    ("audio", "band_r", None, "lsnn", "wf"), ("audio", "band_r", None, "lsnn", "lstm"), ("audio", "band_r", None, "lsnn", "gru"),
    ("audio", "band_r", None, "speck", "wf"), ("audio", "band_r", None, "speck", "speck_float"),
    ("speech", "per", None, "lsnn", "paper_rnn"), ("speech", "per", None, "lsnn", "lstm"),
    ("speech", "per", None, "speck", "speck_float"),
    # with the phoneme 5-gram (collect_speech_lm.py), the speech headline since 2026-11-27
    ("speech", "per", None, "lsnn_lm", "paper_rnn_lm"), ("speech", "per", None, "lsnn_lm", "lsnn"),
    ("speech", "per", None, "speck_lm", "speck"),
    ("speech", "per", None, "lsnn_lm", "lstm_lm"), ("speech", "per", None, "speck_lm", "kf_lm"),
]
LABEL = {"aegru": "autoencoder GRU", "lsnn": "LSNN", "qrnn": "QRNN", "lstm": "LSTM", "speck": "Speck SNN (chip)",
         "wf": "Wiener filter", "kf": "Kalman filter", "gru": "GRU", "speck_float": "Speck SNN (software)",
         "paper_rnn": "paper's RNN", "lsnn_lm": "LSNN", "paper_rnn_lm": "paper's RNN", "speck_lm": "Speck SNN (chip)",
         "lstm_lm": "LSTM", "kf_lm": "Kalman filter"}
# the supplementary tables: per task, groups of rows under a heading; the chip-vs-software rows are kept in the JSON only
TABLES = {
    "motor": [("Motor (I), velocity correlation, 45 sessions", lambda e, m, a, b: e == "motor1"),
              ("Motor (II), velocity correlation, 4 sessions (too few for a test)", lambda e, m, a, b: e == "motor2")],
    "audio": [("Mel-band correlation (the reference paper's metric), 70 utterances",
               lambda e, m, a, b: e == "audio" and m == "band_r" and b != "speck_float"),
              ("Word identification, 72 utterances (mean difference)", lambda e, m, a, b: e == "audio" and m == "word_id")],
    "speech": [("Phoneme error, greedy decoding, 600 sentences",
                lambda e, m, a, b: e == "speech" and not a.endswith("_lm") and b != "speck_float"),
               ("Phoneme error, both decoders with the 5-gram", lambda e, m, a, b: e == "speech" and a.endswith("_lm") and b.endswith("_lm")),
               ("The 5-gram's gain (with it vs without it)", lambda e, m, a, b: e == "speech" and a.endswith("_lm") and not b.endswith("_lm"))],
}
EXP = {"motor1": "Motor (I)", "motor2": "Motor (II)", "audio": "Audio", "speech": "Speech"}


def main():
    vals = defaultdict(dict)                       # (exp, metric, decoder) -> {unit: value}
    for r in csv.DictReader(open(HERE / "data" / "four_fidelity.csv")):
        vals[(r["experiment"], r["metric"], r["decoder"])][(r["group"], r["session"])] = float(r["value"])
    it = defaultdict(list)
    for r in csv.DictReader(open(HERE / "data" / "audio_intelligibility.csv")):
        it[(r["lane"], r["utterance"])].append(float(r["word_id"]))
    for (lane, u), v in it.items():
        vals[("audio", "word_id", lane)][("word", u)] = float(np.mean(v))
    out, rows = [], []
    for exp, metric, group, a, b in COMPARISONS:
        va, vb = vals[(exp, metric, a)], vals[(exp, metric, b)]
        units = sorted(u for u in va if u in vb and (group is None or u[0] == group))
        d = np.array([va[u] - vb[u] for u in units])
        if metric in LOWER_BETTER:
            d = -d                                  # positive = a is better
        res = {"experiment": exp, "metric": metric, "a": a, "b": b, "n": len(d),
               "median_difference": float(np.mean(d) if metric == "word_id" else np.median(d)),
               "a_better": int((d > 0).sum())}
        if len(d) >= 6:
            w = wilcoxon(d)
            res.update({"W": float(w.statistic), "p": float(w.pvalue)})
        out.append(res)
        p = res.get("p")
        ptxt = "--" if p is None else ("$<10^{-%d}$" % int(np.floor(-np.log10(p))) if p < 1e-3 else f"{p:.3f}")
        name = LABEL[b] if a == b + "_lm" else f"{LABEL[a]} vs {LABEL[b]}"     # the 5-gram's gain: one decoder
        diff = f"{res['median_difference']:+.3f}".replace("-", "$-$")
        rows.append((exp, metric, a, b, f"{name} & {diff} & {res['a_better']} of {len(d)} & {ptxt} \\\\"))
        print(f"{exp:7s} {a:>6s} vs {b:<12s} n={len(d):3d}  median diff {res['median_difference']:+.4f}  "
              f"better {res['a_better']:3d}/{len(d)}  p={p if p is not None else '--'}")
    json.dump(out, open(HERE / "data" / "stats_tests.json", "w"), indent=1)
    for task, groups in TABLES.items():
        lines = []
        for head, keep in groups:
            sel = [r[4] for r in rows if keep(*r[:4])]
            if sel:
                lines += ([r"\midrule"] if lines else []) + [r"\multicolumn{4}{@{}l}{\emph{%s}} \\" % head] + sel
        open(HERE / "data" / f"stats_{task}.tex", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
