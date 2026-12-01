"""
Audio: every final decoder per held-out word, both monkeys, in the reference paper's metric (band_r: each mel band's
correlation over the word's frames, Fisher-averaged) and our within-sound spectral match (rho_word).

Cohort and decoders as collect_final (AUDIO_COHORT, the 20-word vocabulary): the reference decoders from the cohort's
pipeline folder; lsnn = the final LSNN streamed over the recording, speck = the Speck SNN on the devkit with its readout
refitted to the chip model's spikes, speck_float = the same networks in software and speck_chip_trained = the chip
with the trained readout (both from the same devkit run), speck_model = the chip model (specksim) with the refitted
readout, which chose both calibrations; the
spiking decoders' 3 seeds are averaged per word.

    python3 collect_audio_fidelity.py   -> data/audio_fidelity.csv   (read by collect_four.py)
"""
from repo_paths import AUDITORY_DATA  # noqa: E402  (the repository's paths.yaml)
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from collect_final import (AUDIO_COHORT, AUDIO_NAMES, AUDIO_SPECK_CHIP, AUDIO_SPECK_TAG, SAMPLES_BEFORE,
                           audio_lsnn_preds, audio_speck_model_preds)
from collect_fidelity import align_raw, fisher_mean_r, sound_frames, spectral_r

HERE = Path(__file__).parent
SEEDS = ("s11", "s1337", "s99")
CHIP_KINDS = {"chip_refit": "speck", "float": "speck_float", "chip": "speck_chip_trained"}   # (trained readout: calibration figure only)


def rows_for(monkey):
    base_dir = Path(AUDITORY_DATA) / monkey / "aSTG" / AUDIO_COHORT
    pipe = base_dir / "pipeline"
    eps = [r for r in csv.DictReader(open(base_dir / "prep" / "epochs.csv")) if r["split"] == "test"]
    base = min(int(r["frame_start"]) for r in eps) - SAMPLES_BEFORE
    y = np.load(pipe / "window_targets_test.npy")
    preds = {d: [np.load(pipe / f"{k}_predict_test.npy")] for k, d in AUDIO_NAMES.items()
             if d != "lsnn" and (pipe / f"{k}_predict_test.npy").is_file()}   # (the pipeline's own LSNN is not ours)
    if "kf" in preds:                               # the Kalman filter's frame split, put on the window split's frames
        preds["kf"] = [align_raw(pipe, preds["kf"][0])]
    for kind, name in CHIP_KINDS.items():
        preds[name] = [np.load(AUDIO_SPECK_CHIP / f"preds_{monkey}_{AUDIO_SPECK_TAG}_{s}/{monkey}/{kind}.npy") for s in SEEDS]
    preds["lsnn"] = [np.load(audio_lsnn_preds(monkey, s)) for s in SEEDS]
    preds["speck_model"] = [np.load(audio_speck_model_preds(monkey, s)) for s in SEEDS]   # the chip model (specksim)
    for d, ps in preds.items():
        assert all(len(p) == len(y) for p in ps), (monkey, d, [len(p) for p in ps], len(y))
    out = []
    for r in eps:
        a, b = int(r["frame_start"]) - SAMPLES_BEFORE - base, int(r["frame_end"]) - SAMPLES_BEFORE - base
        if a < 0 or b > len(y):
            continue
        m = sound_frames(y[a:b].mean(1))
        uid = f"{r['word']}_{r['date']}_{r['epoch_idx']}"
        for d, ps in preds.items():
            ok = np.isfinite(ps[0][a:b, 0])
            if ok.sum() < 3:
                continue
            out.append((monkey, uid, r["word"], d,
                        np.mean([fisher_mean_r(y[a:b][ok], p[a:b][ok]) for p in ps]),
                        np.mean([spectral_r(y[a:b][m & ok], p[a:b][m & ok]) for p in ps])))
    return out


def main():
    df = pd.DataFrame(rows_for("Neil") + rows_for("Gomez"),
                      columns=["monkey", "utterance", "word", "decoder", "band_r", "rho_word"])
    df.to_csv(HERE / "data" / "audio_fidelity.csv", index=False)
    pd.set_option("display.width", 200)
    print("test utterances, median band_r")
    print(df.pivot_table(index="decoder", columns="monkey", values="band_r", aggfunc="median").round(3).to_string())


if __name__ == "__main__":
    main()
