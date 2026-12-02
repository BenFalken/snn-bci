"""
The component ladder: what each part of the two spiking designs contributes, the same way in every task. Each run
starts from the FINAL recipe of its task and design and removes ONE component; the full recipe is run alongside at the
same (reduced) scale, so every comparison is like for like.

    LSNN       full | no recurrence | no adaptation | no synaptic filters | hard reset | last layer read only
    Speck SNN  full | no delays (the present step only, same channels) | hard reset (no membrane floor)

Scale (kept small, the same for every variant of a task):
    motor   6 sessions of monkey I (3 of them NeuroBench's), one seed, each network trained on its own session (no
            pretraining on the others), checkpoint chosen on the chronologically last 10% of its training trials
    audio   monkey N, the final 20-word cohort, seeds 1337 and 11, at most 30 epochs
    speech  the speech trainer's 8 standard sessions, seed 42, 48 epochs (speech/scripts/run_snn_configs.sbatch)
The Speck SNNs are compared in software (sinabs); the chip calibrations are measured on the final networks
(Supplementary Note 3). Task-specific training choices (motor pretraining, the audio frame-to-frame loss) are part
of every variant's recipe, not rungs.

    python3 ladder/make_ladder.py      (from the repository root; writes the run lists below, again after the audio
                                        LSNN arm is chosen: the audio rungs start from collect_final.AUDIO_LSNN_RUN)
    -> ladder/runs_motor.txt, ladder/runs_audio.txt      name | config | data | --set overrides   (ladder/submit_ladder.sh)
       speech/scripts/configs/ladder_speech.txt          name | train.py flags                   (speech trainer)
       speech/scripts/configs/ladder_V2C_nodelay.json    the speech Speck SNN's three networks at the present step only
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
from collect_final import AUDIO_LSNN_RUN, AUDIO_SPECK_RUN  # noqa: E402

MOTOR_SESSIONS = ["indy_20160407_02", "indy_20160622_01", "indy_20160630_01", "indy_20161006_02", "indy_20170124_01",
                  "indy_20170131_02"]
AUDIO_SEEDS = ["1337", "11"]
LSNN_RUNGS = {"full": "", "norec": "model.layers.recurrent=false", "noadapt": "model.layers.adaptive_fraction=0.0",
              "nosyn": "model.layers.tau_syn_ms=null", "hard": "model.layers.reset=hard",
              "lastread": "model.readout.read=last"}


def final_line(path, name, field=2):
    """A run list's line by name: its field-th '|' field onwards (audio: 2, after the config; speech: 1)."""
    for l in open(ROOT / path):
        if l.split("|")[0].strip() == name:
            return l.split("|", field)[field].strip()
    raise SystemExit(f"{name} not in {path}")


def drop(sets, *keys):
    return " ".join(x for x in sets.split() if not x.startswith(tuple(f"{k}=" for k in keys)))


def apply(base, sets):
    """base with every key that sets assigns replaced by sets' value (each key set once)."""
    keys = [x.split("=")[0] for x in sets.split()]
    return " ".join(x for x in (drop(base, *keys) + " " + sets).split())


def main():
    # ---- motor (snndec, CPU): data = the session folder on Oscar
    motor = []
    common = "train.val_frac=0.1 train.select_on=valid train.seed=0"
    speck_final = "model.layers.reset=soft model.layers.min_vmem=-3"          # the final motor Speck SNN
    speck_rungs = {"full": speck_final, "nodelay": speck_final + " model.input.delays=[0]",
                   "hard": "model.layers.reset=hard model.layers.min_vmem=-1"}
    for s in MOTOR_SESSIONS:
        data = f"$SNNBCI_OSCAR_MOTOR_DATA/snn_datasets/bmi/indy/mua_8_group/{s}"   # the layout every final motor run used (snn_config.sh)
        for r, sets in LSNN_RUNGS.items():
            motor.append(f"lsnn_{r}_{s} | motor_lsnn | {data} | {apply(common, sets)}")
        for r, sets in speck_rungs.items():
            motor.append(f"speck_{r}_{s} | motor_speck | {data} | {apply(common, sets)}")
    # ---- audio (snndec, CPU): the final recipes of the run lists, monkey N
    audio = []
    data = "$SNNBCI_OSCAR_HOME/scratch/audio_final20_data/Neil"
    for seed in AUDIO_SEEDS:
        base = drop(final_line("audio/speck/runs_final20_lsnn.txt", f"{AUDIO_LSNN_RUN}_s1337"), "train.seed")
        for r, sets in LSNN_RUNGS.items():
            if r == "hard":     # audio trains on 150-step chunks x 10 substeps without truncation: with the reset blocking
                sets = "model.layers.reset=hard_grad"   # the gradient, it explodes (~1e17, r ~ 0; 2026-12-02); the gradient
            #                     passes through the reset instead, as through soft reset's (same forward pass as 'hard')
            audio.append(f"lsnn_{r}_s{seed} | audio_lsnn | {data} | {apply(base, f'train.epochs=30 train.seed={seed} {sets}')}")
        base = drop(final_line("audio/speck/runs_final20_speck.txt", f"{AUDIO_SPECK_RUN}_s1337"), "train.seed")
        for r, sets in {"full": "", "nodelay": "model.input.delays=[8]",
                        "hard": "model.layers.reset=hard model.layers.min_vmem=-1"}.items():
            audio.append(f"speck_{r}_s{seed} | audio_speck | {data} | {apply(base, f'train.epochs=30 train.seed={seed} {sets}')}")
    # ---- speech (the speech trainer, GPU): sessions and epochs come from the job (SESSIONS, EPOCHS)
    def flags(path, name):
        f = final_line(path, name, 1).split()
        out, skip = [], False
        for x in f:                                  # drop --sessions ... and --epochs N / --data-dir D: set by the job
            if x.startswith("--"):
                skip = x in ("--sessions", "--epochs", "--data-dir")
            if not skip:
                out.append(x)
        return " ".join(out)
    def setflag(fl, flag, *vals):
        f, out, i = fl.split(), [], 0
        while i < len(f):
            if f[i] == flag:
                i += 1
                while i < len(f) and not f[i].startswith("--"):
                    i += 1
                continue
            out.append(f[i]); i += 1
        return " ".join(out + ([flag, *vals] if vals else []))
    L = flags("speech/scripts/configs/final_lsnn.txt", "C_lsnn_nodelay96")
    S = flags("speech/scripts/configs/speck_r21.txt", "S3_soft_floor3")
    spec = json.load(open(ROOT / "speech/scripts/configs/speck_r20_V2C.json"))
    for b in spec:
        b["delays"] = [0]
    json.dump(spec, open(ROOT / "speech/scripts/configs/ladder_V2C_nodelay.json", "w"))
    speech = [
        f"lsnn_full | {L}",
        f"lsnn_norec | {setflag(L, '--recurrent', 'false')}",
        f"lsnn_noadapt | {setflag(L, '--adaptive-fraction', '0')}",
        f"lsnn_nosyn | {setflag(L, '--tau-syn-range', '0', '0')}",
        f"lsnn_hard | {setflag(L, '--reset-type', 'hard')}",
        f"lsnn_lastread | {setflag(L, '--readout-all', 'false')}",
        f"speck_full | {S}",
        f"speck_nodelay | {setflag(setflag(S, '--branch-spec', 'configs/ladder_V2C_nodelay.json'), '--input-delays', '0')}",
        f"speck_hard | {setflag(setflag(S, '--reset-type', 'hard'), '--min-vmem')}",
    ]
    hdr = lambda what: (f"# LADDER ({what}): written by ladder/make_ladder.py, do not edit by hand. One component removed per "
                        f"run from the final recipe (audio LSNN arm {AUDIO_LSNN_RUN}).\n")
    (ROOT / "ladder/runs_motor.txt").write_text(hdr("motor") + "# name | config | data | --set overrides\n" + "\n".join(motor) + "\n")
    (ROOT / "ladder/runs_audio.txt").write_text(hdr("audio") + "# name | config | data | --set overrides\n" + "\n".join(audio) + "\n")
    (ROOT / "speech/scripts/configs/ladder_speech.txt").write_text(
        hdr("speech") + "# SESSIONS: the job's default 8; EPOCHS=48 (ladder/submit_ladder.sh)\n" + "\n".join(speech) + "\n")
    print(f"motor {len(motor)} runs, audio {len(audio)}, speech {len(speech)}")


if __name__ == "__main__":
    main()
