"""
Audio: does the decoded spectrogram identify the word? An intelligibility measure next to the paper's band r.

Band r (each mel band's correlation over the utterance, Fisher-averaged) is dominated by the utterance's loudness curve:
the true loudness curve alone, with a flat spectrum, scores above every decoder. Here each decoder is also scored on

  word_id     closed-vocabulary identification: is the decoded test utterance closer to the true sound of its own word
              than of any other trained word? Templates = the true mel of every TRAINING utterance of the same monkey;
              similarity = correlation of the z-scored spectrogram (bands x frames), best over +-6 frames (240 ms) of
              shift; a word's score = the mean of its 3 best templates. Novel test words (no templates) are skipped.
  rank        the true word's rank among the vocabulary (1 = identified)
  band_r      the paper's metric, on the same utterance
  delta_r     band r of the frame-to-frame CHANGES (np.diff over time): does the decoder follow fast transitions?
  shape_r     spectral shape: at each frame, the correlation over the 128 bands (collect_fidelity.spectral_r)
  margin      word specificity: correlation with its own utterance's true sound minus the mean correlation with the
              other test utterances' (each resampled to 20 time points, z-scored); a word-generic output scores low
  smooth      temporal smoothness: RMS frame-to-frame change / SD over the utterance (all bands pooled); lower = smoother

for the paper's decoders and the exploratory audio variants already trained (EXPLORATORY lanes: not final models),
every seed. Truth and a loudness-only control (the true loudness curve, flat spectrum) are scored too.

    python3 collect_audio_intelligibility.py [--split test|valid] [--lanes kf,wf,...] [--jobs 6]
        -> data/audio_intelligibility.csv (valid: data/audio_intelligibility_valid.csv)
Validation is for choosing among variants (templates are still the training utterances); test is what is reported.
"""
from repo_paths import WORKSPACE  # noqa: E402  (the repository's paths.yaml)
import argparse
import csv
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import video_audio as va                              # the repository's audio pipeline (changes directory to the data root)
from video_audio import g, START
from video_audio_showcase import PipelinePaths, DATASET
from collect_final import AUDIO_SPECK_CHIP, AUDIO_SPECK_TAG, audio_lsnn_preds
from collect_fidelity import fisher_mean_r, align_raw, spectral_r

HERE = Path(__file__).parent
SEEDS = ("s1337", "s11", "s99")
SHIFT, K = 6, 3
F = WORKSPACE / "final_results" / "audio_fine"
INTEL = WORKSPACE / "final_results" / "audio_intel"              # EXPLORATORY round W (audio/speck/runs_intel.txt)


def lanes(m, pipe, split="test"):
    """{lane: {seed: predictions file}} on one split; final decoders first, then EXPLORATORY variants. On 'valid' the
    chip (test only) and the KF (fitted on another split's frames) are left out; the chip model stands in."""
    v = "" if split == "test" else "_valid"
    one = lambda f: {"-": pipe / f}
    L = {"kf": one("kalman_filter_predict_test.npy") if split == "test" else {},
         "wf": one(f"wiener_filter_predict_{split}.npy"),
         "lstm": one(f"lstm_rnn_predict_{split}.npy"), "gru": one(f"gru_rnn_predict_{split}.npy"),
         "lsnn": {s: audio_lsnn_preds(m, s, split) for s in SEEDS},       # final: WLT since 2026-11-30 (collect_final)
         "speck": {s: AUDIO_SPECK_CHIP / f"preds_{m}_{AUDIO_SPECK_TAG}_{s}" / m / "chip_refit.npy" for s in SEEDS}
         if split == "test" else {},
         # EXPLORATORY / earlier variants
         "lsnn_LS1": {s: F / f"{m}_LS1_fine_{s}" / "preds" / f"{split}.npy" for s in SEEDS},  # final until 2026-11-30
         "lsnn_40ms_windows": one(f"lsnn_predict_{split}.npy"),                               # the pipeline's LSNN
         "lsnn_LS0_stream40": {s: F / f"{m}_LS0_stream40_{s}" / "preds" / f"{split}.npy" for s in SEEDS},
         "lsnn_LS2_readout20": {s: F / f"{m}_LS2_fine_ro20_{s}" / "preds" / f"{split}.npy" for s in SEEDS},
         "speck_FS3_model": {s: F / f"{m}_FS3_soft_floor3_{s}" / "refit" / f"preds_event_refit{v}.npy" for s in SEEDS},
         "speck_FS3_software": {s: F / f"{m}_FS3_soft_floor3_{s}" / "refit" / f"preds_software_refit{v}.npy" for s in SEEDS},
         "speck_FT1_hard_model": {s: F / f"{m}_FT1_spikes_{s}" / "refit" / f"preds_event_refit{v}.npy" for s in SEEDS},
         "speck_P5_40ms_model": {s: F / f"{m}_P5_{s}" / "refit" / f"preds_event_refit{v}.npy" for s in SEEDS}}
    for d in sorted(INTEL.glob(f"{m}_*_s*")):                     # round W (audio_intel.sh): new variants, any found
        run, seed = d.name[len(m) + 1:].rsplit("_", 1)
        f = d / "preds" / f"{split}.npy" if run.startswith("WL") else d / "refit" / f"preds_event_refit{v}.npy"
        L.setdefault(("lsnn_" if run.startswith("WL") else "speck_") + run, {})[seed] = f
    return {k: {s: p for s, p in v.items() if p.exists()} for k, v in L.items()}


def zs(a):
    a = a - a.mean()
    return a / (a.std() + 1e-9)


def sim(P, T):
    n, best = min(len(P), len(T)), -9.0
    for s in range(-SHIFT, SHIFT + 1):
        a, b = (P[s:n], T[:n - s]) if s >= 0 else (P[:n + s], T[-s:n])
        if len(a) >= 5:
            best = max(best, float((zs(a) * zs(b)).mean()))
    return best


def smooth(P):
    return float(np.sqrt((np.diff(P, axis=0) ** 2).mean()) / (P.std() + 1e-9))


def cohort(m, split="test"):
    paths = PipelinePaths(str(va.AUDITORY_DATA), m, "aSTG", DATASET)
    y = np.load(paths.pipeline / f"window_targets_{split}.npy")
    full = np.load(paths.pipeline / "window_targets_full.npy")
    ep = list(csv.DictReader(open(paths.prep / "epochs.csv")))
    te = [r for r in ep if r["split"] == split]
    sb = g.SAMPLES_BEFORE
    base = min(int(r["frame_start"]) for r in te) - sb
    a0 = int(te[0]["frame_start"]) - sb
    assert np.allclose(full[a0:a0 + 5], y[a0 - base:a0 - base + 5]), "full/test alignment"
    tr = [r for r in ep if r["split"] == "train"]
    vocab = sorted({r["word"] for r in tr})
    T = [(r["word"], full[max(int(r["frame_start"]) - sb, 0):int(r["frame_end"]) - sb]) for r in tr]
    T = [t for t in T if len(t[1]) >= 20]
    utt = [(f"{r['word']}_{r['date']}_{r['epoch_idx']}", r["word"], int(r["frame_start"]) - sb - base,
            int(r["frame_end"]) - sb - base) for r in te if r["word"] in vocab]
    return paths, y, vocab, T, utt


def score(job):
    m, lane, seed, path = job
    paths, y, vocab, T, utt = COH[m]
    pred = None if path is None else np.load(path)
    if lane == "kf":                                            # fitted on the frame-by-frame split: the paper's alignment
        pred = align_raw(paths.pipeline, pred)
    assert pred is None or len(pred) == len(y), (lane, seed, path)
    tw = np.array([w for w, _ in T])
    prof = lambda S: zs(S[np.linspace(0, len(S) - 1, 20).round().astype(int)]).ravel()   # 20 time points, z-scored
    YP = np.array([prof(y[a:b]) for _, _, a, b in utt])
    out = []
    for uid, word, a, b in utt:
        Y = y[a:b]
        if lane == "truth":
            P = Y
        elif lane == "loudness_only":
            P = np.repeat(Y.mean(1, keepdims=True), Y.shape[1], 1)
        else:
            P = pred[a:b]
            ok = np.isfinite(P).all(1)
            if not ok.all():                                    # (KF only: a frame or two at the test split's edge)
                Y, P = Y[ok], P[ok]
        i = len(out)
        c = YP @ prof(P) / YP.shape[1]                          # correlation with every test utterance's true sound
        margin = float(c[i] - np.delete(c, i).mean())
        s = np.array([sim(P, t) for _, t in T])
        sc = {v: np.sort(s[tw == v])[-K:].mean() for v in vocab}
        rank = sorted(vocab, key=lambda v: -sc[v]).index(word) + 1
        out.append(dict(monkey=m, lane=lane, seed=seed, utterance=uid, word=word, word_id=int(rank == 1), rank=rank,
                        band_r=fisher_mean_r(Y, P) if lane != "loudness_only" else fisher_mean_r(Y, P + 1e-6 * np.random.default_rng(0).standard_normal(P.shape)),
                        delta_r=fisher_mean_r(np.diff(Y, axis=0), np.diff(P, axis=0)) if lane != "loudness_only" else np.nan,
                        shape_r=spectral_r(Y, P) if lane != "loudness_only" else np.nan,
                        smooth=smooth(P), margin=margin, vocab=len(vocab)))
    return out


COH = {}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--lanes", default=None, help="comma-separated subset (default: all available)")
    pa.add_argument("--jobs", type=int, default=6)
    pa.add_argument("--split", default="test", choices=["test", "valid"])
    pa.add_argument("--out", default=None, help="default data/audio_intelligibility[_valid].csv")
    a = pa.parse_args()
    a.out = a.out or str(HERE / "data" / f"audio_intelligibility{'' if a.split == 'test' else '_valid'}.csv")
    a.out = str(Path(a.out) if Path(a.out).is_absolute() else START / a.out)
    jobs = []
    for m in ("Neil", "Gomez"):
        COH[m] = cohort(m, a.split)
        L = lanes(m, COH[m][0].pipeline, a.split)
        jobs += [(m, "truth", "-", None), (m, "loudness_only", "-", None)]
        for lane, files in L.items():
            if a.lanes and lane not in a.lanes.split(","):
                continue
            jobs += [(m, lane, s, p) for s, p in files.items()]
    with get_context("fork").Pool(a.jobs) as pool:
        R = pd.DataFrame([r for rows in pool.map(score, jobs) for r in rows])
    R.to_csv(a.out, index=False)
    per_seed = R.groupby(["lane", "seed"]).agg(word_id=("word_id", "mean"), band_r=("band_r", "median"),
                                               delta_r=("delta_r", "median"), shape_r=("shape_r", "median"),
                                               margin=("margin", "median"),
                                               smooth=("smooth", "median"), n=("word_id", "size")).reset_index()
    summ = per_seed.groupby("lane").agg(word_id=("word_id", "mean"), word_id_min=("word_id", "min"),
                                        word_id_max=("word_id", "max"), band_r=("band_r", "mean"),
                                        delta_r=("delta_r", "mean"), shape_r=("shape_r", "mean"),
                                        margin=("margin", "mean"),
                                        smooth=("smooth", "mean"), seeds=("seed", "size"), n=("n", "first"))
    order = ["truth", "loudness_only", "kf", "wf", "lstm", "gru", "lsnn", "speck"]
    summ = summ.loc[[l for l in order if l in summ.index] + [l for l in summ.index if l not in order]]
    print(f"[{a.split}] {R.utterance.nunique()} held-out utterances of trained words; chance ~{1 / R.vocab.max():.3f}")
    print(summ.round(3).to_string())
    print("wrote", a.out)


if __name__ == "__main__":
    main()
