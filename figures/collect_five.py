"""
The reference study's own five-word task (tree, good, north, cricket, program; Supplementary Note 10): every decoder
retrained on the cohort FIVEWORD_DAYNORM (same rules as the main 20-word cohort, five words), scored three ways on
its test utterances, per monkey:
    band_r       the per-word mel-band correlation of the main results (Fisher-averaged over bands)
    word_id      word identification among the five (chance 20%)
    continuous_r the reference paper's way: each band's correlation over the whole test stretch, averaged over bands
Decoders: Kalman and Wiener filters, LSTM, GRU (the cohort's pipeline folder), the LSNN (F20S, Oscar, TAG=five) and the
Speck SNN on the chip (F20_FS3, devkit run results_audio_five), each spiking decoder over its three seeds.

    python3 collect_five.py      -> data/five_word.csv (per utterance) and data/five_word_summary.csv
"""
from repo_paths import WORKSPACE  # noqa: E402  (the repository's paths.yaml)
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from collect_final import DL, FINAL
import collect_audio_intelligibility as ci                # (changes directory to the audio data root)
from collect_fidelity import align_raw

HERE = Path(__file__).parent
COH = "FIVEWORD_DAYNORM"
SEEDS = ("s1337", "s11", "s99")
REF = {"kf": "kalman_filter", "wf": "wiener_filter", "lstm": "lstm_rnn", "gru": "gru_rnn"}
LSNN = lambda m, s: FINAL / "audio_five" / f"{m}_F20S_{s}" / "preds" / "test.npy"
SPECK = lambda m, s: DL / "results_audio_five" / "audio" / f"preds_{m}_F20_FS3_{s}" / m / "chip_refit.npy"


def continuous(y, p):
    ok = np.isfinite(p).all(1)
    return float(np.mean([np.corrcoef(y[ok, b], p[ok, b])[0, 1] for b in range(y.shape[1])]))


def main():
    ci.DATASET = COH
    rows, cont = [], []
    for m in ("Neil", "Gomez"):
        paths, y, vocab, T, utt = ci.cohort(m, "test")
        ci.COH[m] = (paths, y, vocab, T, utt)
        P = paths.pipeline
        lanes = {k: {"-": P / f"{v}_predict_test.npy"} for k, v in REF.items()}
        lanes["lsnn"] = {s: LSNN(m, s) for s in SEEDS}
        lanes["speck"] = {s: SPECK(m, s) for s in SEEDS}
        for lane, files in lanes.items():
            for s, f in files.items():
                if not Path(f).is_file():
                    continue
                rows += ci.score((m, lane, s, str(f)))
                p = np.load(f)
                p = align_raw(P, p) if lane == "kf" else p
                cont.append(dict(monkey=m, lane=lane, seed=s, continuous_r=continuous(y, p)))
    R, C = pd.DataFrame(rows), pd.DataFrame(cont)
    R.to_csv(HERE / "data" / "five_word.csv", index=False)
    ps = R.groupby(["monkey", "lane", "seed"]).agg(band_r=("band_r", "median"), word_id=("word_id", "mean"),
                                                   n=("word_id", "size")).reset_index()
    ps = ps.merge(C, on=["monkey", "lane", "seed"])
    S = ps.groupby(["monkey", "lane"]).agg(band_r=("band_r", "mean"), word_id=("word_id", "mean"),
                                           continuous_r=("continuous_r", "mean"), seeds=("seed", "size"),
                                           n=("n", "first")).reset_index()
    order = {k: i for i, k in enumerate(["kf", "wf", "lstm", "gru", "lsnn", "speck"])}
    S = S.sort_values(["monkey", "lane"], key=lambda c: c.map(order) if c.name == "lane" else c)
    S.to_csv(HERE / "data" / "five_word_summary.csv", index=False)
    pd.set_option("display.width", 160)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
