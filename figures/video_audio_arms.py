"""
Video: the two final LSNN arms side by side on VALIDATION utterances, for choosing between them by ear without looking
at test. Every validation utterance of one monkey's final cohort (collect_final.AUDIO_COHORT) is played as the true
sound, then by the GRU (an anchor: the best reference decoder) and by the LSNN of each arm (collect_final.
AUDIO_LSNN_ARMS: F20S, standard regularization; F20RS, lighter), each LSNN at its median seed on validation (median
per-word band r). Each lane shows its spectral match within the word's sound, as the test word videos do.

    python3 video_audio_arms.py --subject Neil  --output figures/video_audio_arms_valid_Neil.mp4
    python3 video_audio_arms.py --subject Gomez --output figures/video_audio_arms_valid_Gomez.mp4

Needs Docker running (the pipeline's images, for the audio inversion) and ffmpeg.
"""
from repo_paths import WORKSPACE  # noqa: E402,F401  (the repository's paths.yaml)
import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np

import collect_fidelity as cf
import video_audio as va                              # the repository's audio pipeline (changes directory to the data root)
import video_audio_words as vw
from video_audio import g, PipelinePaths, START, HERE, style
from collect_final import AUDIO_COHORT, AUDIO_LSNN_ARMS, audio_lsnn_preds
from collect_fidelity import fisher_mean_r

SEEDS = ("s1337", "s11", "s99")
ARM_LABEL = {"F20S": "LSNN\n(standard)", "F20RS": "LSNN\n(lighter reg.)"}
ARM_COLOR = {"F20S": style.COLOR["lsnn"], "F20RS": "#8B2E00"}


def utterances(paths, split):
    """(word, date, first row, end row) of every utterance of the split, in its window rows; short words first."""
    rows = [r for r in csv.DictReader(open(paths.prep / "epochs.csv")) if r["split"] == split]
    base = min(int(r["frame_start"]) for r in rows) - g.SAMPLES_BEFORE
    n = len(np.load(paths.pipeline / f"window_targets_{split}.npy", mmap_mode="r"))
    out = []
    for r in rows:
        a, b = int(r["frame_start"]) - g.SAMPLES_BEFORE - base, int(r["frame_end"]) - g.SAMPLES_BEFORE - base
        if 0 <= a and b <= n:
            out.append((r["word"], r["date"], a, b))
    return sorted(out, key=lambda w: (vw.SYLLABLES.get(w[0], 9), w[0], w[1], w[2]))


def median_seed(y, spans, files):
    sc = {s: float(np.median([fisher_mean_r(y[a:b], np.load(f)[a:b]) for _, _, a, b in spans]))
          for s, f in files.items() if Path(f).is_file()}
    return sorted(sc, key=sc.get)[(len(sc) - 1) // 2], sc


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--subject", default="Neil")
    pa.add_argument("--split", default="valid", choices=["valid", "test"])
    pa.add_argument("--output", default=None)
    a = pa.parse_args()
    a.output = a.output or str(HERE / "figures" / f"video_audio_arms_{a.split}_{a.subject}.mp4")
    a.output = str(Path(a.output) if Path(a.output).is_absolute() else START / a.output)
    style.apply()
    paths = PipelinePaths(str(va.AUDITORY_DATA), a.subject, "aSTG", AUDIO_COHORT)
    y = np.load(paths.pipeline / f"window_targets_{a.split}.npy")
    spans = utterances(paths, a.split)
    preds, lanes = {"gru": np.load(paths.pipeline / f"gru_rnn_predict_{a.split}.npy")}, ["gru"]
    style.LABEL["gru"] = "GRU"
    for arm in AUDIO_LSNN_ARMS:
        s, sc = median_seed(y, spans, {s: audio_lsnn_preds(a.subject, s, a.split, run=arm) for s in SEEDS})
        print(f"{arm}: " + ", ".join(f"{k} {v:.3f}" for k, v in sc.items()) + f" -> {s}")
        name = f"lsnn_{arm}"
        preds[name] = np.load(audio_lsnn_preds(a.subject, s, a.split, run=arm))
        style.LABEL[name] = ARM_LABEL.get(arm, f"LSNN\n{arm}")
        style.COLOR[name] = ARM_COLOR.get(arm, style.COLOR["lsnn"])
        style.HIGHLIGHT.add(name)
        lanes.append(name)
    for n, v in preds.items():
        assert len(v) == len(y), (n, len(v), len(y))
    tmp = tempfile.mkdtemp(prefix="paper_audio_arms_video_")
    clips = []
    for i, (word, date, wa, wb) in enumerate(spans):
        s, e, mask = vw.first_utterance(y, wa, wb, vw.CLIP)
        scores = {n: cf.spectral_r(y[s:e][mask], preds[n][s:e][mask]) for n in lanes}
        audios, mels = {}, {}
        audios["truth"], truth_mel = g.reconstruct_audio(y[s:e], paths, f"arms_{i:02d}_{word}_truth")
        for n in lanes:
            audios[n], mels[n] = g.reconstruct_audio(preds[n][s:e], paths, f"arms_{i:02d}_{word}_{n}")
        m = min(len(truth_mel), *[len(v) for v in mels.values()])
        title = (f"Heard word: ‘{word}’   (monkey {a.subject[0]}, {'validation' if a.split == 'valid' else 'test'} "
                 f"utterance, day {date.replace('_', '/')})")
        clips += va.render_word(word, {k: v[:m] for k, v in mels.items()}, truth_mel[:m], audios, tmp, i, title,
                                scores=scores, score_label="spectral match within the word's sound")
        print(f"'{word}' ({date}): " + "  ".join(f"{n} {v:.2f}" for n, v in scores.items()), flush=True)
    va.assemble(clips, a.output, tmp)
    print("wrote", a.output)


if __name__ == "__main__":
    main()
