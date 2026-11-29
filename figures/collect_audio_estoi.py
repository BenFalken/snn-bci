"""
Audio: ESTOI (extended short-time objective intelligibility; Jensen & Taal 2016) of each decoder's reconstructed sound,
the standard objective intelligibility measure in speech reconstruction, next to word ID (collect_audio_intelligibility.py).

Each decoded mel spectrogram is turned into sound by the pipeline's own inversion (undo the scaler, then Griffin-Lim,
as videos 3-5), and scored against the TRUE mel spectrogram turned into sound the same way, so that only the decoding
differs (the inversion's own loss is common to both). One utterance = the test word epoch's frames (as band r and word
ID). To run the inversion once per decoder rather than per utterance, a decoder's utterances are joined with 15 frames
(600 ms) of near-silence between them (each band's 1st percentile over the test targets) and cut apart afterwards.
ESTOI ranges 0-1 (1 = the reference); pystoi drops the reference's silent frames.

    python3 collect_audio_estoi.py [--split test|valid] [--lanes gru,lsnn,...]   (every seed)
        -> data/audio_estoi[_valid].csv

Needs Docker running (the pipeline's images) and pystoi.
"""
from repo_paths import WORKSPACE  # noqa: E402,F401  (the repository's paths.yaml)
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pystoi import stoi

import video_audio as va                              # noqa: F401  (changes directory to the data root)
from video_audio import g, START
import collect_audio_intelligibility as ci
from collect_fidelity import align_raw

HERE = Path(__file__).parent
GAP = 15
SPF = int(round(g.SAMPLING_RATE * g.MEL_FRAME_SHIFT_MS / 1000))   # samples per mel frame


def joined(segs, pad):
    parts, starts, t = [], [], 0
    for s in segs:
        parts += [pad[None].repeat(GAP, 0), s]
        starts.append(t + GAP)
        t += GAP + len(s)
    parts.append(pad[None].repeat(GAP, 0))
    return np.concatenate(parts).astype(np.float32), starts


def invert(m, lane, seed, mel, paths, split):
    tag = f"estoi_{split}_{m}_{lane}_{seed}".replace("-", "x")
    audio, _ = g.reconstruct_audio(mel, paths, tag)
    for f in (paths.pipeline / f"tmp_{tag}_scaled.npy", paths.pipeline / f"tmp_{tag}_unscaled.npy"):
        f.unlink(missing_ok=True)
    return audio


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--split", default="test", choices=["test", "valid"])
    pa.add_argument("--lanes", default=None)
    pa.add_argument("--jobs", type=int, default=3)
    a = pa.parse_args()
    out = HERE / "data" / f"audio_estoi{'' if a.split == 'test' else '_valid'}.csv"
    rows = []
    for m in ("Neil", "Gomez"):
        paths, y, vocab, T, utt = ci.cohort(m, a.split)
        pad = np.percentile(y, 1, axis=0)
        L = ci.lanes(m, paths.pipeline, a.split)
        jobs = [("truth", "-", y), ("loudness_only", "-", np.repeat(y.mean(1, keepdims=True), y.shape[1], 1))]
        for lane, files in L.items():
            if a.lanes and lane not in a.lanes.split(","):
                continue
            for s, f in files.items():
                p = np.load(f)
                p = align_raw(paths.pipeline, p) if lane == "kf" else p
                jobs.append((lane, s, p))
        segs = {}
        for lane, s, p in jobs:
            seg = [p[a0:b0] for _, _, a0, b0 in utt]
            seg = [np.where(np.isfinite(x), x, pad) for x in seg]          # KF: a frame or two at the split's edge
            segs[(lane, s)] = joined(seg, pad)
        with ThreadPoolExecutor(a.jobs) as ex:
            wav = dict(zip(segs, ex.map(lambda k: invert(m, k[0], k[1], segs[k][0], paths, a.split), segs)))
        ref, starts = wav[("truth", "-")], segs[("truth", "-")][1]
        for (lane, s), w in wav.items():
            for (uid, word, a0, b0), st in zip(utt, starts):
                i, j = st * SPF, (st + b0 - a0) * SPF
                r, d = ref[i:j], w[i:j]
                n = min(len(r), len(d))
                rows.append(dict(monkey=m, lane=lane, seed=s, utterance=uid, word=word,
                                 estoi=float(stoi(r[:n], d[:n], int(g.SAMPLING_RATE), extended=True))))
        print(f"{m}: {len(segs)} inversions, {len(utt)} utterances")
    R = pd.DataFrame(rows)
    R.to_csv(out, index=False)
    per_seed = R.groupby(["lane", "seed"]).estoi.median().reset_index()
    summ = per_seed.groupby("lane").estoi.agg(["mean", "min", "max", "size"])
    order = ["truth", "loudness_only", "kf", "wf", "lstm", "gru", "lsnn", "speck"]
    summ = summ.loc[[l for l in order if l in summ.index] + [l for l in summ.index if l not in order]]
    print(f"[{a.split}] median ESTOI per utterance (mean over seeds of each seed's median)")
    print(summ.round(3).to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
