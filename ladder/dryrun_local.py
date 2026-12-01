"""
Dry run of every motor and audio ladder line on this machine: the line's exact config and overrides, the data
swapped for the local copies, one short epoch (train.epochs=1; audio: a sliver of the recording), into OUT. Checks
that every variant builds, trains and scores before anything goes to Oscar.

    python3 ladder/dryrun_local.py OUT [--only motor|audio] [--match lsnn_nosyn]
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import AUDITORY_DATA, MOTOR_DATA  # noqa: E402

LOCAL = {"$SNNBCI_OSCAR_MOTOR_DATA": str(MOTOR_DATA),
         "$SNNBCI_OSCAR_HOME/scratch/audio_final20_data/Neil": f"{AUDITORY_DATA}/Neil/aSTG/ALLWORDS_VOCAB20_DAYNORM/pipeline"}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("out")
    pa.add_argument("--only", choices=["motor", "audio"])
    pa.add_argument("--match", default="")
    a = pa.parse_args()
    seen, bad = set(), []
    for exp in ("motor", "audio"):
        if a.only and exp != a.only:
            continue
        for line in open(ROOT / f"ladder/runs_{exp}.txt"):
            if line.startswith("#") or not line.strip():
                continue
            name, cfg, data, sets = [x.strip() for x in line.split("|")]
            rung = re.sub(r"_(indy_\d+_\d+|s\d+)$", "", name)
            if (exp, rung) in seen or a.match not in name:      # one line per rung is enough
                continue
            seen.add((exp, rung))
            for k, v in LOCAL.items():
                data = data.replace(k, v)
            extra = ["train.epochs=1"] + (["train.coverage=0.02"] if exp == "audio" else [])
            cmd = [sys.executable, "-W", "ignore", "-m", "snndec.train", f"snndec/configs/{cfg}.yaml", "--data", data,
                   "--out", f"{a.out}/{exp}_{rung}", "--device", "cpu", "--set", *sets.split(), *extra]
            if exp == "motor":
                cmd[cmd.index("--out"):cmd.index("--out")] = ["--scalers", "motor/snn_training/velocity_scalers.json"]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "2"})
            ep = [l for l in r.stdout.splitlines() if l.startswith("epoch")]
            ok = r.returncode == 0 and ep
            print(f"[{'ok' if ok else 'FAIL'}] {exp} {rung}: {ep[-1][:110] if ep else (r.stderr.strip().splitlines() or ['?'])[-1][:200]}",
                  flush=True)
            if not ok:
                bad.append(name)
    print("all variants ran" if not bad else f"FAILED: {bad}")


if __name__ == "__main__":
    main()
