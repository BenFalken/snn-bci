"""
Showcase video (for slides and for sharing; NOT the headline result): for each heard word, the one test utterance that
the final decoders reconstructed best, from either monkey, played as the true sound and then by the GRU, the LSTM, the
LSNN and the Speck SNN on the chip (readout refitted), each with its spectral match within the word's sound. The LSNN
and Speck lanes are each network's MEDIAN seed per monkey (median per-word band r on test), named on screen. The full,
unselected results are video_audio_words_final_{Neil,Gomez}.mp4.

Selection: every test utterance of both monkeys' cohorts (collect_final.AUDIO_COHORT) is scored on the clip shown (1.6 s
around its first utterance, sound frames only) by each of the four decoders; per word, the utterance with the highest
mean over the four is kept, so no single decoder is favoured. The video says on screen how each clip was chosen.

    python3 video_audio_showcase.py [--output figures/video_audio_showcase_final.mp4]
"""
from repo_paths import WORKSPACE  # noqa: E402  (the repository's paths.yaml)
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

import collect_fidelity as cf
import video_audio as va                              # the repository's audio pipeline (changes directory to the data root)
import video_audio_words as vw
from video_audio import g, PipelinePaths, START, style
from collect_final import AUDIO_COHORT, audio_lsnn_preds, audio_speck_chip_preds
from collect_fidelity import fisher_mean_r

DATASET = AUDIO_COHORT
LANES = [("gru", "gru_rnn"), ("lstm", "lstm_rnn"), ("lsnn", "lsnn"), ("speck", None)]
SEEDS = ("s1337", "s11", "s99")


SEEDS_SHOWN = {}                                      # subject -> {"lsnn": seed, "speck": seed}


def test_words_spans(subject):
    """The test split's window targets and each word epoch's rows in them (window i targets frame i + 8)."""
    paths = PipelinePaths(str(va.AUDITORY_DATA), subject, "aSTG", DATASET)
    eps = [r for r in csv.DictReader(open(paths.prep / "epochs.csv")) if r["split"] == "test"]
    b0 = min(int(r["frame_start"]) for r in eps) - g.SAMPLES_BEFORE
    y = np.load(paths.pipeline / "window_targets_test.npy")
    spans = [(int(r["frame_start"]) - g.SAMPLES_BEFORE - b0, int(r["frame_end"]) - g.SAMPLES_BEFORE - b0) for r in eps]
    return y, [(a, b) for a, b in spans if a >= 0 and b <= len(y)]


def median_of(subject, paths_by_seed):
    """The seed whose median per-word band r on test is the middle one, from {seed: predictions file}."""
    y, spans = test_words_spans(subject)
    sc = {s: float(np.median([fisher_mean_r(y[a:b], np.load(f)[a:b]) for a, b in spans]))
          for s, f in paths_by_seed.items() if Path(f).is_file()}
    pick = sorted(sc, key=sc.get)[(len(sc) - 1) // 2]
    print(f"  {subject}: " + ", ".join(f"{k} {v:.3f}" for k, v in sc.items()) + f" -> {pick}")
    return pick


def cohort_final(subject):
    """The final audio decoders on one monkey's test split: GRU, LSTM, the LSNN and the Speck SNN on the chip, each
    spiking one at its median seed."""
    paths = PipelinePaths(str(va.AUDITORY_DATA), subject, "aSTG", DATASET)
    y = np.load(paths.pipeline / "window_targets_test.npy")
    preds = {n: np.load(paths.pipeline / f"{dec}_predict_test.npy") for n, dec in (("gru", "gru_rnn"), ("lstm", "lstm_rnn"))}
    lf = {s: audio_lsnn_preds(subject, s) for s in SEEDS}
    cf = {s: audio_speck_chip_preds(subject, s) for s in SEEDS}
    seeds = {"lsnn": median_of(subject, lf), "speck": median_of(subject, cf)}
    preds["lsnn"], preds["speck"] = np.load(lf[seeds["lsnn"]]), np.load(cf[seeds["speck"]])
    SEEDS_SHOWN[subject] = seeds
    assert all(len(p) == len(y) for p in preds.values())
    return paths, y, preds


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--output", default=None)
    pa.add_argument("--multi-first", type=int, default=0, metavar="N",
                    help="open with N clips of multi-syllable words (2+ syllables), the utterances the Speck lane decodes "
                         "best (at most 2 per word; longest words first), then every one-syllable word's best utterance")
    pa.add_argument("--plain-titles", action="store_true", help="leave the selection note out of each clip's title "
                    "(state how the clips were chosen wherever the video is shown)")
    pa.add_argument("--speck-first", action="store_true", help="order the words by how far the Speck lane is ahead of "
                    "the other lanes' mean on the clip (its strongest first) instead of by syllables")
    a = pa.parse_args()
    a.output = a.output or "figures/video_audio_showcase_final.mp4"
    a.output = str(Path(a.output) if Path(a.output).is_absolute() else START / a.output)
    style.apply()
    style.LABEL.update(speck="Speck", gru="GRU", lstm="LSTM", lsnn="LSNN")
    data = {m: cohort_final(m) for m in ("Neil", "Gomez")}
    order_lanes = [n for n, _ in LANES]
    best = {}                                          # word -> (mean score, subject, date, s, e, mask, scores)
    cands = []                                         # every scored utterance, (word, entry)
    for m, (paths, y, preds) in data.items():
        for word, date, wa, wb in vw.test_words(paths, 0, every=True):
            s, e, mask = vw.first_utterance(y, wa, wb, vw.CLIP)
            if mask.sum() < 3:
                continue
            sc = {n: cf.spectral_r(y[s:e][mask], preds[n][s:e][mask]) for n in order_lanes}
            mean = float(np.mean(list(sc.values())))   # the selection: all four decoders equally
            cands.append((word, (mean, m, date, s, e, mask, sc)))
            if word not in best or mean > best[word][0]:
                best[word] = (mean, m, date, s, e, mask, sc)
    tag = "final"                                       # names the intermediate files
    if a.speck_first:                                  # the Speck lane's lead over the others' mean, largest first
        lead = {w: best[w][6]["speck"] - np.mean([v for n, v in best[w][6].items() if n != "speck"]) for w in best}
        order = sorted(best, key=lambda w: -lead[w])
    else:
        order = sorted(best, key=lambda w: (vw.SYLLABLES.get(w, 9), w))
    plan = [(w, best[w], "the best-decoded utterance of this word") for w in order]
    if a.multi_first:                                  # multi-syllable words first, Speck's best utterances of them
        syl = lambda w: vw.SYLLABLES.get(w, 9)
        multi, per_word = [], {}
        for w, ent in sorted(((w, ent) for w, ent in cands if syl(w) >= 2), key=lambda c: -c[1][6]["speck"]):
            if per_word.get(w, 0) < 2 and len(multi) < a.multi_first:
                multi.append((w, ent)); per_word[w] = per_word.get(w, 0) + 1
        multi.sort(key=lambda c: (-syl(c[0]), -c[1][6]["speck"]))
        mono = sorted((w for w in best if syl(w) == 1), key=lambda w: w)
        plan = ([(w, ent, "one of the Speck SNN's best-decoded utterances of this word") for w, ent in multi]
                + [(w, best[w], "the best-decoded utterance of this word") for w in mono])
    print(f"{len(plan)} clips:")
    tmp = tempfile.mkdtemp(prefix="paper_audio_showcase_")
    clips = []
    for i, (word, entry, why) in enumerate(plan):
        mean, m, date, s, e, mask, sc = entry
        paths, y, preds = data[m]
        print(f"  {word:12s} monkey {m[0]}, {date}, rows {s}:{e}, mean {mean:.2f} | "
              + "  ".join(f"{n} {v:.2f}" for n, v in sc.items()))
        audios, mels = {}, {}
        audios["truth"], truth_mel = g.reconstruct_audio(y[s:e], paths, f"showcase{tag}_{i:02d}_{word}_truth")
        for n in order_lanes:
            audios[n], mels[n] = g.reconstruct_audio(preds[n][s:e], paths, f"showcase{tag}_{i:02d}_{word}_{n}")
        k = min(len(truth_mel), *[len(v) for v in mels.values()])
        title = (f"Heard word: ‘{word}’   (monkey {m[0]}, day {date.replace('_', '/')}"
                 + ("" if a.plain_titles else f"; {why}; LSNN and Speck (chip): median seeds "
                    f"{SEEDS_SHOWN[m]['lsnn']} / {SEEDS_SHOWN[m]['speck']}") + ")")
        clips += va.render_word(word, {n: v[:k] for n, v in mels.items()}, truth_mel[:k], audios, tmp, i, title,
                                scores=sc, score_label="spectral match within the word's sound")
    va.assemble(clips, a.output, tmp)
    print("wrote", a.output)


if __name__ == "__main__":
    main()
