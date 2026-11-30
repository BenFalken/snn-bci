"""
Listening file (EXPLORATORY, round W): one held-out test utterance of every word, played as the true sound, then each
decoder's reconstruction in turn, so the LSNN before (LS1) and after (WLT: frame-to-frame loss, synapses capped at
300 ms) can be judged by ear next to the GRU and the Speck SNN.

Each lane's decoded mel spectrogram is inverted by the pipeline's own inversion (undo the scaler, Griffin-Lim; as the
videos and collect_audio_estoi.py), all of a lane's utterances in one call, joined by near-silence and cut apart
afterwards. Every clip is peak-normalized (to compare content, not loudness). For the LSNN and Speck lanes, the seed
with the median test word identification is used (data/audio_intelligibility.csv).

    python3 listen_audio_lsnn.py [--lanes truth,gru,lsnn,lsnn_WLT_deriv1_tau300,speck] [--out ~/Downloads/audio_listen]
        -> <out>/<Monkey>_listen.wav and <Monkey>_listen.txt (start time of every clip)

Needs Docker running (the pipeline's images).
"""
from repo_paths import WORKSPACE  # noqa: E402,F401  (the repository's paths.yaml)
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

import video_audio as va                              # noqa: F401  (changes directory to the data root)
from video_audio import g
import collect_audio_intelligibility as ci
from collect_audio_estoi import joined, invert, SPF, GAP

HERE = Path(__file__).parent
NAME = {"truth": "true sound", "gru": "GRU", "lstm": "LSTM", "lsnn": "LSNN (paper, LS1)",
        "lsnn_WLT_deriv1_tau300": "LSNN (WLT: 300 ms synapses + frame-to-frame loss)", "speck": "Speck SNN (chip)"}


def median_seed(scores, monkey, lane, files):
    s = scores[(scores.monkey == monkey) & (scores.lane == lane)].groupby("seed").word_id.mean()
    s = s[s.index.isin([str(k) for k in files])]
    if s.empty:
        return next(iter(files))
    med = s.sort_values().index[(len(s) - 1) // 2]
    return next(k for k in files if str(k) == med)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--lanes", default="truth,gru,lsnn,lsnn_WLT_deriv1_tau300,speck")
    pa.add_argument("--out", default=str(Path.home() / "Downloads" / "audio_listen"))
    a = pa.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(HERE / "data" / "audio_intelligibility.csv", dtype={"seed": str})
    sr = int(g.SAMPLING_RATE)
    for m in ("Neil", "Gomez"):
        paths, y, vocab, T, utt = ci.cohort(m, "test")
        pad = np.percentile(y, 1, axis=0)
        first = {}
        for k, (uid, word, a0, b0) in enumerate(utt):
            first.setdefault(word, k)
        pick = [utt[k] for k in sorted(first.values(), key=lambda k: utt[k][1])]
        L = ci.lanes(m, paths.pipeline, "test")
        clips, used = {}, {}
        for lane in a.lanes.split(","):
            if lane == "truth":
                p, seed = y, "-"
            elif lane in L and L[lane]:
                seed = median_seed(scores, m, lane, L[lane])
                p = np.load(L[lane][seed])
            else:
                print(f"[{m}] no predictions for {lane}: left out")
                continue
            seg = [np.where(np.isfinite(x), x, pad) for x in (p[a0:b0] for _, _, a0, b0 in pick)]
            mel, starts = joined(seg, pad)
            wav = invert(m, f"listen_{lane}", seed, mel, paths, "test")
            clips[lane] = [wav[st * SPF:(st + b0 - a0) * SPF] for (_, _, a0, b0), st in zip(pick, starts)]
            used[lane] = seed
            print(f"[{m}] {lane} (seed {seed}) inverted")
        lanes = list(clips)
        gap, between = np.zeros(int(0.35 * sr)), np.zeros(int(1.0 * sr))
        parts, cue, t = [], [], 0.0
        for i, (uid, word, _, _) in enumerate(pick):
            for lane in lanes:
                c = clips[lane][i].astype(np.float64)
                c = 0.8 * c / max(np.abs(c).max(), 1e-9)
                cue.append(f"{t:7.2f} s  {word:10s} {NAME.get(lane, lane)}")
                parts += [c, gap]
                t += (len(c) + len(gap)) / sr
            parts.append(between)
            t += len(between) / sr
        audio = np.concatenate(parts)
        wavfile.write(out / f"{m}_listen.wav", sr, (audio * 32767).astype(np.int16))
        (out / f"{m}_listen.txt").write_text(
            f"{m}: one held-out test utterance per word ({len(pick)} words); per word: "
            + ", ".join(f"{NAME.get(l, l)}" + (f" [seed {used[l]}]" if used[l] != "-" else "") for l in lanes)
            + "\nEach clip is peak-normalized.\n\n" + "\n".join(cue) + "\n")
        print(f"wrote {out / f'{m}_listen.wav'} ({len(audio) / sr / 60:.1f} min) and its cue sheet")
        for lane in lanes:
            (paths.results / f"estoi_test_{m}_listen_{lane}_{used[lane]}".replace("-", "x")).with_suffix(".wav") \
                .unlink(missing_ok=True)


if __name__ == "__main__":
    main()
