"""
EXPLORATORY (2026-12-11): the wide motor Speck SNN (speck_delay_soft_wide, 256-512-512) against the final one
(speck_delay_soft, 128-256-256), both in software, per session on its test trials: velocity correlation (mean over the
two axes, as the paper) for every session that has both checkpoints. Run on Oscar, where the test splits are:

    sbatch motor/relax_motor_score.sbatch        -> $SNNBCI_OSCAR_MOTOR_DATA/relax_motor/scores.csv (+ summary printed)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snndec import data  # noqa: E402
from snndec.convert import load  # noqa: E402

SUBJ = {"indy": ("bmi", "mua_8_group"), "loco": ("bmi", "mua_8_group"), "jenkins_m1": ("hkm", "mua")}
NETS = {"final": "per_session_delay_soft_binarized_val", "wide": "per_session_delay_soft_wide_binarized_val"}


def score(ckpt, sdir, scalers):
    model, _ = load(str(ckpt))
    model.eval()
    scale = data.velocity_scaler(str(sdir), scalers)
    trials = data.motor_split(str(sdir), "test", scalers)
    with torch.no_grad():
        P = np.concatenate([data.unscale_velocity(model(torch.as_tensor(t.x)[None])[0].numpy(), *scale)
                            for t in trials])
    Y = np.concatenate([data.unscale_velocity(t.y, *scale) for t in trials])
    return float(np.mean([np.corrcoef(P[:, k], Y[:, k])[0, 1] for k in range(Y.shape[1])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motor-data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    md, scalers = Path(a.motor_data), str(ROOT / "motor" / "snn_training" / "velocity_scalers.json")
    rows = []
    for subj, (exp, sub) in SUBJ.items():
        ck = md / "snn_checkpoints" / exp / subj
        wide = ck / NETS["wide"]
        if not wide.is_dir():
            continue
        for s in sorted(p.name for p in wide.iterdir() if (p / "best_model_weights.pth").is_file()):
            sdir = md / "snn_datasets" / exp / subj / sub / s
            r = {"subject": subj, "session": s}
            for k, f in NETS.items():
                c = ck / f / s / "best_model_weights.pth"
                r[k] = score(c, sdir, scalers) if c.is_file() else np.nan
            print(f"  {subj} {s}: final {r['final']:.3f}  wide {r['wide']:.3f}", flush=True)
            rows.append(r)
    df = pd.DataFrame(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out) / "scores.csv", index=False)
    df["group"] = df.subject.map({"indy": "Motor (I)", "loco": "Motor (I)", "jenkins_m1": "Motor (II)"})
    for g, d in df.dropna().groupby("group"):
        dd = d.wide - d.final
        print(f"{g}: {len(d)} sessions | median cc final {d.final.median():.3f}, wide {d.wide.median():.3f} | "
              f"wide - final median {dd.median():+.3f}, wide better on {(dd > 0).sum()}/{len(d)}")


if __name__ == "__main__":
    main()
