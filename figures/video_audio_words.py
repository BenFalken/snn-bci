"""
Video: heard words of one monkey's final cohort (collect_final.AUDIO_COHORT: the 20-word vocabulary, every human-verified
utterance, per-day normalized, split by whole utterances at random), decoded by the reference ANN(s), the LSNN and the
Speck SNN on the chip. Every clip is a test utterance (a new recording of a word the decoders trained on), played as the
true sound and then once per decoder, at real time, with each decoder's correlation with the truth so far (the renderer
of video_audio.py).

A word epoch holds the spoken word twice; the clip is the 1.6 s around the epoch's loudest moment.

    python3 video_audio_words.py --all --within --subject Neil --output figures/video_audio_words_final_Neil.mp4
        every test utterance; GRU, LSTM, LSNN and Speck lanes, each scored by spectral match within the word's sound
    python3 video_audio_words.py --all --within --lanes wf,speck --subject Gomez
        only the chosen lanes, for listening side by side
    python3 video_audio_words.py --within --lanes lstm,lsnn,speck --subject Neil \
        --utterances laboratory_07_20_10_13,good_07_20_10_27,reflection_07_20_10_39,zoo_08_06_13_6,banana_07_20_10_9,victory_07_19_11_22 \
        --output figures/video_audio_showcase_Neil.mp4
        Supplementary Video 6: six test words of monkey N, hand-picked for clarity (one instance per word; each
        decoder's spectral match >= 0.67, the chip's dynamic range kept, most words identified by all three)
    python3 video_audio_words.py --within --lanes lstm,lsnn --subject Neil \
        --utterances sequence_08_06_13_70,zoo_08_06_13_6,tree_07_31_13_8,laboratory_07_31_13_72,reflection_08_06_13_71,victory_07_19_11_22,banana_07_20_10_9 \
        --output figures/video_audio_teaser_Neil.mp4
        a teaser outside the paper: the LSTM and LSNN on seven hand-picked test words

The LSNN and Speck lanes are the final networks (collect_final: audio_lsnn_preds, audio_speck_chip_preds), each at its
median seed for the monkey (median per-word band r on test) unless --lsnn-seed / --speck-seed name one.

Needs Docker running (the pipeline's sklearn_preprocess_test and mikko_test images) and ffmpeg.
"""

from repo_paths import WORKSPACE  # noqa: E402  (the repository's paths.yaml)
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import collect_fidelity as cf
import video_audio as va                              # the repository's audio pipeline (changes directory to the data root)
from video_audio import g, PipelinePaths, START, HERE, style

from collect_final import AUDIO_COHORT, audio_lsnn_preds, audio_speck_chip_preds

DATASET = AUDIO_COHORT
ANN = {"lstm_rnn": "lstm", "gru_rnn": "gru", "simple_rnn": "simple_rnn", "dense_nn": "dense_nn"}
CLIP = 40                                             # frames (40 ms) per clip
LANE_FILES = {"gru": "gru_rnn", "lstm": "lstm_rnn", "lsnn": "lsnn", "wf": "wiener_filter", "wc": "wiener_cascade",
              "speck": "speck_snn"}                   # lane -> the pipeline's <name>_predict_test.npy (speck: chip)


SYLLABLES = {"two": 1, "zoo": 1, "moo": 1, "cool": 1, "good": 1, "tree": 1, "fuel": 1, "north": 1,
             "apple": 2, "window": 2, "error": 2, "cricket": 2, "program": 2, "macaque": 2,
             "banana": 3, "sequence": 3, "quality": 3, "victory": 3, "reflection": 3, "laboratory": 4,
             "bloop": 1, "pop": 1, "goop": 1}


def test_words(paths, n, seed=0, every=False, pick=None, per_word=1, utterances=None):
    """(word, date, first row, end row) in the test window rows: one instance per word, n words in random order; with
    every, all test instances, short words first (by syllables, then alphabetically); with pick (a list of words), the
    first per_word instances (in the fixed random order) of each picked word, in the order given."""
    rows = [r for r in csv.DictReader(open(paths.prep / "epochs.csv")) if r["split"] == "test"]
    base = min(int(r["frame_start"]) for r in rows) - g.SAMPLES_BEFORE      # window i targets frame i + 8
    if utterances:                                   # these test utterances (<word>_<date>_<epoch_idx>), in this order
        by = {f"{r['word']}_{r['date']}_{r['epoch_idx']}": r for r in rows}
        return [(by[u]["word"], by[u]["date"], int(by[u]["frame_start"]) - g.SAMPLES_BEFORE - base,
                 int(by[u]["frame_end"]) - g.SAMPLES_BEFORE - base) for u in utterances]
    n_test = len(np.load(paths.pipeline / "window_targets_test.npy", mmap_mode="r"))
    rng = np.random.default_rng(seed)
    first = {}
    for i in rng.permutation(len(rows)):
        r = rows[i]
        a, b = int(r["frame_start"]) - g.SAMPLES_BEFORE - base, int(r["frame_end"]) - g.SAMPLES_BEFORE - base
        if pick and r["word"] not in pick:
            continue
        if (every or pick or r["word"] not in first) and 0 <= a and b <= n_test:
            first[(r["word"], i) if every or pick else r["word"]] = (r["word"], r["date"], a, b)
    if pick:
        return [w for word in pick for w in [v for k, v in first.items() if k[0] == word][:per_word]]
    if every:
        return sorted(first.values(), key=lambda w: (SYLLABLES.get(w[0], 9), w[0], w[1], w[2]))
    return list(first.values())[:n]


def first_utterance(truth, a, b, length):
    """The clip of `length` rows around the epoch's first utterance (an epoch holds the word twice), and its sound
    frames (collect_fidelity.sound_frames on the whole epoch, so the same mask as the figure)."""
    m = cf.sound_frames(truth[a:b].mean(1))
    on = a + int(np.argmax(m))
    s = min(max(a, on - 8), b - length)
    return s, s + length, m[s - a:s - a + length]


def loudest(truth, a, b, length):
    e = np.convolve(truth[a:b].mean(1), np.ones(5) / 5, "same")
    c = a + int(np.argmax(e))
    s = min(max(a, c - length // 2), b - length)
    return s, s + length


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--ann", default="gru_rnn", choices=sorted(ANN))
    pa.add_argument("--words", type=int, default=8)
    pa.add_argument("--all", action="store_true", help="every test instance of every word, short words first")
    pa.add_argument("--pick", default=None, help="comma-separated words to show, in this order (e.g. the "
                    "multisyllabic ones: banana,sequence,quality,victory,reflection,laboratory)")
    pa.add_argument("--utterances", default=None, help="comma-separated test utterances (<word>_<date>_<epoch_idx>, as in "
                    "data/audio_intelligibility.csv), shown in this order")
    pa.add_argument("--per-word", type=int, default=1, help="with --pick: test instances shown per word")
    pa.add_argument("--within", action="store_true",
                    help="GRU and LSTM lanes, each scored by spectral match within the word's sound (fidelity figure panel c)")
    pa.add_argument("--output", default=str(HERE / "figures" / "video_audio_words.mp4"))
    pa.add_argument("--speck-seed", default="median", choices=["median", "s11", "s1337", "s99"],
                    help="which seed of the Speck SNN's chip run plays in the Speck lane")
    pa.add_argument("--lsnn-seed", default="median", choices=["median", "s11", "s1337", "s99"],
                    help="which seed of the LSNN plays in the LSNN lane")
    pa.add_argument("--subject", default="Neil", help="Neil or Gomez")
    pa.add_argument("--dataset", default=DATASET)
    pa.add_argument("--lanes", default=None,
                    help="comma-separated lanes after the truth, from " + ",".join(LANE_FILES) +
                         " (default: the ANN(s), the LSNN and Speck)")
    pa.add_argument("--speck-preds", default=None, help="the Speck lane's test predictions (default: the final network's "
                    "chip run at --speck-seed)")
    pa.add_argument("--lsnn-preds", default=None, help="the LSNN lane's test predictions (default: the final LSNN at "
                    "--lsnn-seed)")
    pa.add_argument("--extra", action="append", default=[], metavar="NAME=LABEL=PATH",
                    help="one more lane after the LSNN, from its test predictions (e.g. a retrained LSNN); repeatable")
    pa.add_argument("--note", default=None, help="text added to every clip's title (e.g. which networks are shown)")
    a = pa.parse_args()
    a.output = str(Path(a.output) if Path(a.output).is_absolute() else START / a.output)
    style.apply()
    style.LABEL["speck"] = "Speck"
    style.LABEL["gru"] = "GRU"
    style.LABEL["lsnn"] = "LSNN"
    style.LABEL["wf"] = "Wiener filter"
    paths = PipelinePaths(str(va.AUDITORY_DATA), a.subject, "aSTG", a.dataset)
    if a.lanes:
        lanes = [(n, LANE_FILES[n]) for n in a.lanes.split(",")]
    else:
        lanes = ([("gru", "gru_rnn"), ("lstm", "lstm_rnn")] if a.within else [(ANN[a.ann], a.ann)]) + \
            [("lsnn", "lsnn"), ("speck", "speck_snn")]
    targets = np.load(paths.pipeline / "window_targets_test.npy")
    preds = {n: np.load(paths.pipeline / f"{dec}_predict_test.npy") for n, dec in lanes if n not in ("speck", "lsnn")}
    if "lsnn" in preds or any(n == "lsnn" for n, _ in lanes):  # the final LSNN (streamed), not the pipeline's
        if a.lsnn_preds is None:
            from video_audio_showcase import median_of
            seeds = {s: audio_lsnn_preds(a.subject, s) for s in ("s1337", "s11", "s99")}
            a.lsnn_preds = seeds[median_of(a.subject, seeds) if a.lsnn_seed == "median" else a.lsnn_seed]
        preds["lsnn"] = np.load(a.lsnn_preds)
    for k, spec in enumerate(a.extra):                       # extra lanes, placed right after the LSNN
        name, label, path = spec.split("=", 2)
        preds[name] = np.load(path)
        style.LABEL[name] = label.replace("\\n", "\n")
        style.COLOR.setdefault(name, ["#8B2E00", "#5A1E00"][k % 2])
        at = next((j + 1 for j, (n, _) in enumerate(lanes) if n == "lsnn"), len(lanes))
        lanes.insert(at + k, (name, None))
    for n, v in preds.items():
        assert len(v) == len(targets), f"{n}: {len(v)} test rows, the targets have {len(targets)}"
    # the chip's Hidden 3 spikes read by the readout refitted to the chip's firing on the training stream
    if a.speck_preds is None:
        from video_audio_showcase import median_of
        seeds = {s: audio_speck_chip_preds(a.subject, s) for s in ("s1337", "s11", "s99")}
        a.speck_preds = seeds[median_of(a.subject, seeds) if a.speck_seed == "median" else a.speck_seed]
    preds["speck"] = np.load(a.speck_preds)
    assert len(preds["speck"]) == len(targets), (len(preds["speck"]), len(targets))
    tmp = tempfile.mkdtemp(prefix="paper_audio_words_video_")
    clips = []
    for i, (word, date, wa, wb) in enumerate(test_words(paths, a.words, every=a.all,
                                                     pick=a.pick.split(",") if a.pick else None, per_word=a.per_word,
                                                     utterances=a.utterances.split(",") if a.utterances else None)):
        if a.within:
            s, e, mask = first_utterance(targets, wa, wb, CLIP)
            scores = {n: cf.spectral_r(targets[s:e][mask], preds[n][s:e][mask]) for n, _ in lanes}
        else:
            (s, e), scores = loudest(targets, wa, wb, CLIP), None
        print(f"'{word}' ({date}): test rows {s}:{e}")
        audios, mels = {}, {}
        audios["truth"], truth_mel = g.reconstruct_audio(targets[s:e], paths, f"paper_words_{i:02d}_{word}_truth")
        for n, _ in lanes:
            audios[n], mels[n] = g.reconstruct_audio(preds[n][s:e], paths, f"paper_words_{i:02d}_{word}_{n}")
        m = min(len(truth_mel), *[len(v) for v in mels.values()])
        title = (f"Heard word: ‘{word}’   (monkey {a.subject[0]}, test utterance, day {date.replace('_', '/')}"
                 + (f"; {a.note}" if a.note else "") + ")")
        clips += va.render_word(word, {k: v[:m] for k, v in mels.items()}, truth_mel[:m], audios, tmp, i, title,
                                scores=scores, score_label="spectral match within the word's sound" if scores else None)
        if scores:
            print("   " + "  ".join(f"{n} {v:.2f}" for n, v in scores.items()))
    va.assemble(clips, a.output, tmp)
    print("wrote", a.output)


if __name__ == "__main__":
    main()
