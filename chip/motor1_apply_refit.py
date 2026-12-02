"""
Motor (I)'s Speck SNNs with the common chip readout (2026-12-02): apply each session's linear readout, fitted on
Oscar to the chip model's spikes on its training trials (chip/motor1_soft_refit.sbatch), to the devkit's recorded
test spikes of the final run (results_motor_soft/.../<session>_arrays.npz: speck_counts, y_true). No new chip run.
Also checks that the checkpoint fitted on Oscar is the one that ran on the chip (md5).

    python3 chip/motor1_apply_refit.py [--refit DIR] [--chip DIR]
    -> <refit DIR>/<session>_test.json (cc_x, cc_y, rmse, r2_x, r2_y; and the population-vector readout's, for reference)
       and <session>_pred.npy, read by figures/collect_four.py (MOTOR1_REFIT)
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor_chip import refit_decode  # noqa: E402

DL = Path.home() / "Downloads"


def r2(p, y):
    return float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def rmse(p, y):
    """The motor pipeline's RMSE (combined_metrics.json): the mean of the x and y RMSEs."""
    return float(np.mean(np.sqrt(((p - y) ** 2).mean(0))))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--refit", default=str(DL / "final_results" / "motor1_refit_soft"))
    pa.add_argument("--chip", default=str(DL / "results_motor_soft" / "motor" / "final_v3_soft"))
    a = pa.parse_args()
    R, C = Path(a.refit), Path(a.chip)
    md5 = dict(l.split() for l in open(R / "checkpoints.md5")) if (R / "checkpoints.md5").is_file() else {}
    rows = []
    for f in sorted(R.glob("*_readout.npz")):
        s = f.name[:-len("_readout.npz")]
        subj = s.split("_")[0]
        z = np.load(C / subj / "sessions" / f"{s}_arrays.npz")
        y, counts = z["y_true"].astype(np.float64), z["speck_counts"]
        pred = refit_decode(counts, f)
        ck = list(C.glob(f"_speck_{subj}_x*/{s}/best_model_weights.pth"))
        same = None
        if ck and s in md5:
            same = hashlib.md5(open(ck[0], "rb").read()).hexdigest() == md5[s]
        out = dict(session=s, chosen=json.load(open(R / f"{s}.json"))["chosen"], same_checkpoint=same,
                   rmse=rmse(pred, y),
                   cc_x=float(np.corrcoef(pred[:, 0], y[:, 0])[0, 1]), cc_y=float(np.corrcoef(pred[:, 1], y[:, 1])[0, 1]),
                   r2_x=r2(pred[:, 0], y[:, 0]), r2_y=r2(pred[:, 1], y[:, 1]))
        pv = z["pred_speck"].astype(np.float64)
        out["population_vector"] = dict(rmse=rmse(pv, y),
                                        cc=float(np.mean([np.corrcoef(pv[:, i], y[:, i])[0, 1] for i in (0, 1)])))
        json.dump(out, open(R / f"{s}_test.json", "w"), indent=1)
        np.save(R / f"{s}_pred.npy", pred.astype(np.float32))
        rows.append(out)
        print(f"{s}: cc {(out['cc_x'] + out['cc_y']) / 2:.3f} (population vector {out['population_vector']['cc']:.3f}), "
              f"rmse {out['rmse']:.1f} ({out['population_vector']['rmse']:.1f}){'' if same is not False else '  !! checkpoint differs'}")
    if rows:
        cc = [(r["cc_x"] + r["cc_y"]) / 2 for r in rows]
        pv = [r["population_vector"]["cc"] for r in rows]
        print(f"\n{len(rows)} sessions: median cc {np.median(cc):.3f} (population vector {np.median(pv):.3f}); "
              f"better in {sum(c > p for c, p in zip(cc, pv))}; checkpoints identical: "
              f"{sum(r['same_checkpoint'] is True for r in rows)} of {len(rows)}")


if __name__ == "__main__":
    main()
