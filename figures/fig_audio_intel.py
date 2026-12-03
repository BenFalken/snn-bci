"""
Audio: does the decoded sound carry the word? The paper's band correlation against three measures of what makes a word
recognizable, on the test utterances of both monkeys (collect_final.AUDIO_COHORT).

    (a) band r            the reference paper's metric (per-utterance, Fisher-averaged over the 128 bands)
    (b) word ID           closed-vocabulary identification: the decoded utterance is matched against the true training
                          mel spectrograms of every word (best of +-6 frames of shift, mean of each word's 3 best
                          templates); chance 1/vocabulary size. Dashed: the true spectrogram; dotted: loudness alone.
    (c) word specificity  correlation with its own utterance's truth minus the mean with the other test utterances'
                          (both resampled to 20 time points, z-scored): how much of the output is this word's, not any word's
    (d) ESTOI             of the Griffin-Lim resynthesis, against the true spectrogram resynthesized the same way

Bars: mean over seeds (LSNN and Speck, three seeds; dots: each seed); every utterance of both monkeys pooled.

    python3 fig_audio_intel.py   (data/audio_intelligibility.csv, data/audio_estoi.csv) -> figures/fig_audio_intel.pdf
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import style

HERE = Path(__file__).parent
DECS = ["kf", "wf", "lstm", "gru", "lsnn", "speck"]
LANE = {d: d for d in DECS}          # round W: point lsnn/speck at an adopted variant's lane here


def per_seed(df, col):
    d = df[df.lane.isin(list(LANE.values()) + ["truth", "loudness_only"])]
    return d.groupby(["lane", "seed"])[col].mean().reset_index()


def panel(ax, s, col, ylabel, title, ref=None, chance=None):
    x = np.arange(len(DECS))
    for i, d in enumerate(DECS):
        v = s[s.lane == LANE[d]][col].to_numpy()
        ax.bar(i, v.mean(), 0.66, color=style.COLOR[d], alpha=0.85 if d in style.HIGHLIGHT else 0.6, lw=0)
        if len(v) > 1:
            ax.scatter(np.full(len(v), i) + np.linspace(-0.14, 0.14, len(v)), v, s=7, color=style.INK, zorder=3, lw=0)
        ax.text(i, max(v.mean(), v.max()) + 0.025, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=5.8,
                color=style.INK)                            # above the highest seed dot
    for key, ls, lab in ((ref, "--", "true spectrogram"), ("loudness_only", ":", "loudness only")):
        if key is None:
            continue
        v = s[s.lane == key][col]
        if len(v):
            ax.axhline(v.mean(), color=style.MUTED, ls=ls, lw=0.8)
            ax.text(len(DECS) - 0.4, v.mean(), lab, ha="left", va="center", fontsize=5.8, color=style.MUTED,
                    clip_on=False)
    if chance is not None:
        ax.axhline(chance, color=style.MUTED, ls="-", lw=0.5)
        ax.text(len(DECS) - 0.4, chance, "chance", ha="left", va="center", fontsize=5.8, color=style.MUTED,
                clip_on=False)
    ax.set_xticks(x)
    ax.set_xticklabels([style.SHORT[d].replace("\n", " ") for d in DECS], fontsize=6.2, rotation=0)
    for t, d in zip(ax.get_xticklabels(), DECS):
        t.set_fontweight("bold" if d in style.HIGHLIGHT else "normal")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=7.2, loc="left")
    ax.grid(axis="x", visible=False)


def main():
    style.apply()
    it = pd.read_csv(HERE / "data" / "audio_intelligibility.csv")
    es = pd.read_csv(HERE / "data" / "audio_estoi.csv")
    fig, axes = plt.subplots(2, 2, figsize=(style.DOUBLE, 100 * style.MM))
    axes = axes.ravel()
    panel(axes[0], per_seed(it, "band_r"), "band_r", "mel-band correlation", "Paper's metric")
    panel(axes[1], per_seed(it, "word_id"), "word_id", "words identified (share)", "Word identification",
          ref="truth", chance=1 / it.vocab.max())
    panel(axes[2], per_seed(it, "margin"), "margin", "own word minus other words (r)", "Word specificity",
          ref="truth")
    panel(axes[3], per_seed(es, "estoi"), "estoi", "ESTOI", "Intelligibility (ESTOI)")
    for ax in axes:                                   # one 0-1 scale in every panel, as the fidelity figure
        ax.set_ylim(0, 1.0)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
    for ax, l in zip(axes, "abcd"):
        style.panel_label(ax, l, x=-0.16)
    fig.tight_layout(w_pad=6, h_pad=1.5)
    style.save(fig, HERE / "figures" / "fig_audio_intel")
    for col, df in (("band_r", it), ("word_id", it), ("margin", it), ("estoi", es)):
        s = per_seed(df, col)
        print(col, {d: round(s[s.lane == LANE[d]][col].mean(), 3) for d in DECS})


if __name__ == "__main__":
    main()
