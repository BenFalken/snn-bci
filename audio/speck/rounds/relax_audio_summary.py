"""
EXPLORATORY (2026-12-11): the 96-channel audio Speck SNNs (runs_relax_audio.txt) against the final F20_FS3, per held-out
word in the paper's metric (band_r, seeds averaged per word, as figures/collect_audio_fidelity.py), in the chip model
with the refitted readout (what chose the final network's calibration) and in software. Validation and test.

    python3 audio/speck/rounds/relax_audio_summary.py   -> final_results/audio_relax96/summary.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "figures"))
from repo_paths import AUDITORY_DATA, WORKSPACE  # noqa: E402
from collect_final import AUDIO_COHORT, SAMPLES_BEFORE  # noqa: E402
from collect_fidelity import fisher_mean_r  # noqa: E402

FR = Path(WORKSPACE) / "final_results"
VARIANTS = {"F20_FS3 (final, 48x9)": FR / "audio_final20" / "{m}_F20_FS3_{s}",
            "X96D5 (96x5, fits chip)": FR / "audio_relax96" / "{m}_X96D5_{s}",
            "X96D9 (96x9, 2.2x memory)": FR / "audio_relax96" / "{m}_X96D9_{s}"}
SEEDS = ("s1337", "s11", "s99")
KINDS = {"chip model": "preds_event_refit", "software": "preds_software_refit"}


def rows(m, split):
    base_dir = Path(AUDITORY_DATA) / m / "aSTG" / AUDIO_COHORT
    eps = [r for r in csv.DictReader(open(base_dir / "prep" / "epochs.csv")) if r["split"] == split]
    base = min(int(r["frame_start"]) for r in eps) - SAMPLES_BEFORE
    y = np.load(base_dir / "pipeline" / f"window_targets_{split}.npy")
    out = []
    for v, pat in VARIANTS.items():
        for kind, f in KINDS.items():
            fn = [Path(str(pat).format(m=m, s=s)) / "refit" / f"{f}{'' if split == 'test' else '_valid'}.npy"
                  for s in SEEDS]
            if not all(p.is_file() for p in fn):
                continue
            ps = [np.load(p) for p in fn]
            for r in eps:
                a, b = int(r["frame_start"]) - SAMPLES_BEFORE - base, int(r["frame_end"]) - SAMPLES_BEFORE - base
                if a < 0 or b > len(y):
                    continue
                ok = np.isfinite(ps[0][a:b, 0])
                if ok.sum() < 3:
                    continue
                out.append((m, split, v, kind, f"{r['word']}_{r['date']}_{r['epoch_idx']}",
                            np.mean([fisher_mean_r(y[a:b][ok], p[a:b][ok]) for p in ps])))
    return out


def main():
    df = pd.DataFrame([x for m in ("Neil", "Gomez") for sp in ("valid", "test") for x in rows(m, sp)],
                      columns=["monkey", "split", "variant", "kind", "utterance", "band_r"])
    out = FR / "audio_relax96"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_word.csv", index=False)
    med = df.groupby(["kind", "split", "variant", "monkey"]).band_r.median().unstack("monkey")
    med["both"] = df.groupby(["kind", "split", "variant"]).band_r.median()
    pd.set_option("display.width", 200)
    print("median per-word band_r (seeds averaged per word)\n" + med.round(3).to_string())
    med.round(4).to_csv(out / "summary.csv")
    # paired per word against the final, chip model, test
    t = df[(df.kind == "chip model") & (df.split == "test")].pivot_table(index=["monkey", "utterance"],
                                                                        columns="variant", values="band_r")
    ref = "F20_FS3 (final, 48x9)"
    for v in t.columns:
        if v != ref:
            d = (t[v] - t[ref]).dropna()
            print(f"test, chip model, {v} - final: median {d.median():+.3f}, better on {(d > 0).sum()}/{len(d)} words")
    for m in ("Neil", "Gomez"):
        for s in SEEDS:
            for v in ("X96D5", "X96D9"):
                j = FR / "audio_relax96" / f"{m}_{v}_{s}" / "sweep.json"
                if j.is_file():
                    print(f"  {m} {v} {s}: layer-1 x{json.load(open(j))['chosen_scale']}")


if __name__ == "__main__":
    main()
