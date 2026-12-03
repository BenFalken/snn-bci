"""
Motor (I)'s soft-reset Speck SNNs in software on their test trials (the reference for Supplementary Figure S3e: the
chip's accuracy as a share of software, with the population-vector readout it was trained with and the refitted linear
readout). Velocity correlation, mean of x and y, every test trial concatenated.

    python3 calibration_motor1_software.py   -> data/calibration_motor1.json (per session: software, chip trained
                                                readout, chip refitted readout)
"""
from repo_paths import WORKSPACE  # noqa: E402
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snndec import data                      # noqa: E402
from snndec.convert import load              # noqa: E402
from paths import MOTOR_DATA                 # noqa: E402

HERE = Path(__file__).parent
CK = WORKSPACE / "motor_val_soft" / "per_session_delay_soft_binarized_val"
REFIT = WORKSPACE / "final_results" / "motor1_refit_soft"
SCALERS = str(HERE.parent / "motor" / "snn_training" / "velocity_scalers.json")


def main():
    base = Path(MOTOR_DATA) / "snn_datasets" / "bmi"
    out = {}
    with torch.no_grad():
        for line in open(HERE.parent / "motor" / "speck_l1_factors_val_soft.txt"):
            if line.startswith("#") or line.split()[0] not in ("indy", "loco"):
                continue
            subj, s, _ = line.split()
            model, _ = load(str(CK / s / "best_model_weights.pth"))
            model.eval()
            sdir = str(base / subj / "mua_8_group" / s)
            scale = data.velocity_scaler(sdir, SCALERS)
            trials = data.motor_split(sdir, "test", SCALERS)
            P = np.concatenate([data.unscale_velocity(model(torch.as_tensor(t.x)[None])[0].numpy(), *scale) for t in trials])
            Y = np.concatenate([data.unscale_velocity(t.y, *scale) for t in trials])
            sw = float(np.mean([np.corrcoef(P[:, k], Y[:, k])[0, 1] for k in (0, 1)]))
            r = json.load(open(REFIT / f"{s}_test.json"))
            out[s] = dict(software=sw, chip_trained=r["population_vector"]["cc"], chip_refit=(r["cc_x"] + r["cc_y"]) / 2)
            print(f"{s}: software {sw:.3f}, chip {out[s]['chip_trained']:.3f} -> {out[s]['chip_refit']:.3f}", flush=True)
    json.dump(out, open(HERE / "data" / "calibration_motor1.json", "w"), indent=1)
    v = np.array([[o["software"], o["chip_trained"], o["chip_refit"]] for o in out.values()])
    print(f"{len(v)} sessions; mean share of software: trained readout {v[:, 1].mean() / v[:, 0].mean():.3f}, "
          f"refitted {v[:, 2].mean() / v[:, 0].mean():.3f}")


if __name__ == "__main__":
    main()
