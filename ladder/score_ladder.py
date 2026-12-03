"""
Scores the component ladder (ladder/README.md) in each task's own metric, on its test split, and draws the figure.
From the repository root, after bash ladder/fetch_ladder.sh:

    python3 ladder/score_ladder.py [--fetched DIR] [--jobs 4]

    motor   velocity correlation (mean of x and y) over each session's test trials, per session (6 sessions, 1 seed)
    audio   mel-band correlation per held-out utterance (the reference paper's metric, Fisher-averaged over bands) and
            word identification, monkey N's 20-word test set, per seed (2 seeds); the networks are streamed over the
            recording first (snndec.evaluate, as the final networks)
    speech  greedy phoneme error (no language model) on the test partition at the epoch of lowest test CTC loss (the
            trainer's --selection-metric loss, as the final speech networks), 1 seed

Each rung's fidelity is compared with its own design's full recipe at the same scale: share of fidelity lost
= 1 - rung / full, where fidelity is the correlation (motor, audio) or 1 - phoneme error (speech). Runs not yet
finished (no 'done' marker) are scored from their best checkpoint so far and flagged 'partial'.

    Motor's test splits live on Oscar: score them there first (sbatch ladder/score_motor.sbatch, from the repository
    root), and fetch_ladder.sh brings back ladder/results/ladder_scores_motor.csv.

    -> ladder/results/ladder_scores.csv     one row per run x unit (session, utterance or the speech test set)
       ladder/results/ladder_summary.csv    per task x design x rung: median fidelity, share lost, n
       figures/figures/fig_ladder.{pdf,png} one panel per design; per removed component (by mean loss) a bar per task (kept / lost)
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures"))
OUT = ROOT / "ladder" / "results"

RUNGS = {"lsnn": ["full", "norec", "noadapt", "nosyn", "hard", "lastread"], "speck": ["full", "nodelay", "hard"]}
RUNG_LABEL = {"full": "full recipe", "norec": "no recurrence", "noadapt": "no adaptation",
              "nosyn": "no synaptic filters", "hard": "hard reset", "lastread": "last layer read only",
              "nodelay": "no input delays"}
TICK = {"norec": "no\nrecurrence", "noadapt": "no\nadaptation", "nosyn": "no synaptic\nfilters",
        "hard": "hard\nreset", "lastread": "last layer\nread only", "nodelay": "no input\ndelays"}
TASKS = ["motor", "audio", "speech"]
TASK_LABEL = {"motor": "Motor (I)", "audio": "Audio", "speech": "Speech"}


def env(name):
    v = os.environ.get(name)
    if v:
        return v
    out = subprocess.run(["bash", "-c", f"source '{ROOT}/snnbci_env.sh' >/dev/null 2>&1; echo ${name}"],
                         capture_output=True, text=True).stdout.strip()
    return out


def run_names(path, field=0):
    return [ln.split("|")[field].strip() for ln in open(path) if ln.strip() and not ln.lstrip().startswith("#")]


def split_name(name):
    """lsnn_noadapt_indy_20160407_02 -> ('lsnn', 'noadapt', 'indy_20160407_02'); lsnn_full_s1337 -> (..., 's1337')."""
    design, rung, unit = name.split("_", 2) + [""] * (3 - len(name.split("_", 2)))
    return design, rung, unit


# ---------------------------------------------------------------- motor
def score_motor(fetched, motor_data=None):
    import torch
    from snndec import data
    from snndec.convert import load
    scalers = str(ROOT / "motor" / "snn_training" / "velocity_scalers.json")
    base = Path(motor_data or env("SNNBCI_MOTOR_DATA")) / "snn_datasets" / "bmi" / "indy" / "mua_8_group"
    rows = []
    for name in run_names(ROOT / "ladder" / "runs_motor.txt"):
        d = fetched / "scratch" / "ladder_motor" / name
        if not (d / "best.pt").is_file():
            continue
        design, rung, session = split_name(name)
        model, _ = load(str(d / "best.pt"))
        model.eval()
        sdir = str(base / session)
        if not Path(sdir, "test").is_dir():
            sys.exit(f"no test split at {sdir}: score motor on Oscar (sbatch ladder/score_motor.sbatch), then fetch")
        scale = data.velocity_scaler(sdir, scalers)
        trials = data.motor_split(sdir, "test", scalers)
        with torch.no_grad():
            P = np.concatenate([data.unscale_velocity(model(torch.as_tensor(t.x)[None])[0].numpy(), *scale)
                                for t in trials])
        Y = np.concatenate([data.unscale_velocity(t.y, *scale) for t in trials])
        cc = float(np.mean([np.corrcoef(P[:, k], Y[:, k])[0, 1] for k in range(Y.shape[1])]))
        rows.append(dict(task="motor", design=design, rung=rung, seed="0", unit=session, metric="velocity_cc",
                         value=cc, fidelity=cc, partial=not (d / "done").is_file()))
        print(f"  motor {name}: cc {cc:.3f}", flush=True)
    return rows


# ---------------------------------------------------------------- audio
def audio_preds(fetched, name, pipeline, cache):
    d = fetched / "scratch" / "ladder_audio" / name
    if not (d / "best.pt").is_file():
        return None
    out = cache / name
    stamp = out / "ckpt_mtime"
    mt = str((d / "best.pt").stat().st_mtime)
    if (out / "test.npy").is_file() and stamp.is_file() and stamp.read_text() == mt:
        return out / "test.npy"
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "snndec.evaluate", "audio", str(d / "best.pt"),
                        "--data", str(pipeline), "--save-predictions", str(out)], cwd=ROOT, capture_output=True,
                       text=True, env={**os.environ, "OMP_NUM_THREADS": "3"})
    (out / "eval.txt").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not (out / "test.npy").is_file():
        print(f"  audio {name}: evaluation failed (see {out / 'eval.txt'})")
        return None
    stamp.write_text(mt)
    return out / "test.npy"


def score_audio(fetched, jobs):
    import collect_audio_intelligibility as ci           # changes directory to the audio data root
    from collect_final import AUDIO_COHORT
    pipeline = Path(env("SNNBCI_AUDITORY_DATA")) / "Neil" / "aSTG" / AUDIO_COHORT / "pipeline"
    cache = Path(env("SNNBCI_SNN_RUNS")) / "ladder_audio_preds"
    names = run_names(ROOT / "ladder" / "runs_audio.txt")
    with ThreadPoolExecutor(jobs) as ex:
        preds = dict(zip(names, ex.map(lambda n: audio_preds(fetched, n, pipeline, cache), names)))
    ci.COH["Neil"] = ci.cohort("Neil", "test")
    # the utterances the paper scores (figures/data/audio_fidelity.csv drops one that runs past the test windows' end)
    fid = pd.read_csv(ROOT / "figures" / "data" / "audio_fidelity.csv")
    scored = set(fid[(fid.monkey == "Neil") & (fid.decoder == "lsnn")].utterance)
    rows = []
    for name, p in preds.items():
        if p is None:
            continue
        design, rung, seed = split_name(name)
        partial = not (fetched / "scratch" / "ladder_audio" / name / "done").is_file()
        for u in ci.score(("Neil", name, seed, str(p))):
            if u["utterance"] not in scored:
                continue
            rows += [dict(task="audio", design=design, rung=rung, seed=seed, unit=u["utterance"], metric="band_r",
                          value=u["band_r"], fidelity=u["band_r"], partial=partial),
                     dict(task="audio", design=design, rung=rung, seed=seed, unit=u["utterance"], metric="word_id",
                          value=u["word_id"], fidelity=np.nan, partial=partial)]
        r = pd.DataFrame([x for x in rows if x["unit"] and x["rung"] == rung and x["design"] == design
                          and x["seed"] == seed])
        print(f"  audio {name}: band r {r[r.metric == 'band_r'].value.median():.3f}, "
              f"word ID {r[r.metric == 'word_id'].value.mean():.3f}", flush=True)
    return rows


# ---------------------------------------------------------------- speech
EPOCH = re.compile(r"^Epoch (\d+)/(\d+) .*?\| test loss ([0-9.]+) \| test PER ([0-9.]+)")


def score_speech(fetched):
    logs = sorted((fetched / "snn-bci" / "speech" / "scripts" / "snn_logs").glob("SNN_RUN_*_*.out"))
    names = run_names(ROOT / "speech" / "scripts" / "configs" / "ladder_speech.txt")
    rows, seen = [], {}
    for f in logs:
        head = f.read_text(errors="ignore").splitlines()[:3]
        m = next((re.search(r"ladder_speech/(\S+?):", h) for h in head if "ladder_speech/" in h), None)
        if not m:
            continue
        name = m.group(1)
        ep = [EPOCH.match(ln) for ln in f.read_text(errors="ignore").splitlines()]
        ep = [(int(e.group(1)), int(e.group(2)), float(e.group(3)), float(e.group(4))) for e in ep if e]
        if not ep:
            continue
        if name in seen and len(seen[name]) >= len(ep):       # a resubmitted run: keep the longer log
            continue
        seen[name] = ep
    for name, ep in seen.items():
        if name not in names:
            continue
        design, rung, _ = split_name(name)
        best = min(ep, key=lambda e: e[2])
        partial = ep[-1][0] < ep[-1][1]
        rows.append(dict(task="speech", design=design, rung=rung, seed="42", unit="test", metric="per_greedy",
                         value=best[3], fidelity=1 - best[3], partial=partial, epoch=best[0]))
        print(f"  speech {name}: PER {best[3]:.3f} at epoch {best[0]} of {ep[-1][0]}"
              + (" (partial)" if partial else ""), flush=True)
    return rows


# ---------------------------------------------------------------- summary and figure
def summarize(S):
    F = S[S.fidelity.notna()]
    per_seed = F.groupby(["task", "design", "rung", "seed"]).fidelity.median().reset_index()   # median over units
    g = per_seed.groupby(["task", "design", "rung"]).fidelity.mean().rename("fidelity").reset_index()
    full = g[g.rung == "full"].set_index(["task", "design"]).fidelity
    g["share_lost"] = [1 - r.fidelity / full.get((r.task, r.design), np.nan) for r in g.itertuples()]
    wid = S[S.metric == "word_id"].groupby(["task", "design", "rung"]).value.mean().rename("word_id")
    g = g.merge(wid, on=["task", "design", "rung"], how="left")
    part = S.groupby(["task", "design", "rung"]).partial.any().rename("partial")
    n = S[S.fidelity.notna()].groupby(["task", "design", "rung"]).unit.nunique().rename("units")
    g = g.merge(part, on=["task", "design", "rung"]).merge(n, on=["task", "design", "rung"])
    g["order"] = [RUNGS[d].index(r) if r in RUNGS.get(d, []) else 99 for d, r in zip(g.design, g.rung)]
    return g.sort_values(["design", "order", "task"]).drop(columns="order")


def figure(g, out):
    """Vertical bars, one per task within each removed component (sorted by mean loss over the tasks): the solid bar is
    the fidelity kept (% of the full recipe's); the hatched, lighter part above it, up to 100%, is what was lost (drawn
    as the deletions of Supplementary Figure S4). Task colours as in Figure 1 (figures/fig_tasks.py)."""
    import matplotlib.pyplot as plt
    import style
    style.apply()
    plt.rcParams["hatch.linewidth"] = 0.6
    colors = {"motor": "#332288", "audio": "#117733", "speech": "#AA4499"}         # fig_tasks.COL
    n = {d: len(RUNGS[d]) - 1 for d in RUNGS}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True,
                             gridspec_kw=dict(width_ratios=[n["lsnn"] + 0.4, n["speck"] + 0.4], wspace=0.08))
    w = 0.26
    for ax, design, title in zip(axes, ("lsnn", "speck"), ("LSNN", "Speck SNN")):
        G = g[(g.design == design) & (g.rung != "full")]
        rungs = list(G.groupby("rung").share_lost.mean().sort_values().index)       # least to greatest mean loss
        x = np.arange(len(rungs))
        for k, task in enumerate(TASKS):
            for i, r in enumerate(rungs):
                row = G[(G.task == task) & (G.rung == r)]
                if not len(row):
                    continue
                xx = x[i] + (k - 1) * w
                kept = 100 * (1 - row.share_lost.iloc[0])
                ax.bar(xx, kept, width=w * 0.92, color=colors[task], edgecolor="white", linewidth=0.4,
                       label=TASK_LABEL[task] if i == 0 else None)
                lost = 100 - kept
                if lost >= 0.5:
                    ax.bar(xx, lost, bottom=kept, width=w * 0.92, color=colors[task], alpha=0.45, hatch="////",
                           edgecolor="white", linewidth=0.4)
                    ax.text(xx, 101.5, f"\u2212{lost:.0f}", ha="center", va="bottom", fontsize=5.6, color=colors[task])
        ax.set_xticks(x)
        ax.set_xticklabels([TICK[r] for r in rungs], fontsize=7)
        ax.set_xlim(-0.6, len(rungs) - 0.4)
        ax.set_title(title, fontsize=9, fontweight="bold", loc="left")
        ax.tick_params(axis="x", length=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    axes[0].set_ylim(0, 112)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("fidelity kept (% of full recipe)", fontsize=7.5)
    axes[0].tick_params(axis="y", labelsize=7)
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color="#777777", alpha=0.45, hatch="////", ec="white", lw=0.4))
    l.append("lost")
    axes[0].legend(h, l, fontsize=7, frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                   borderaxespad=0.2, handlelength=1.2, columnspacing=1.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight", dpi=300)
    print("wrote", out.with_suffix(".pdf"))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--fetched", default=None, help="default $SNNBCI_SNN_RUNS/ladder_fetch (ladder/fetch_ladder.sh)")
    pa.add_argument("--jobs", type=int, default=4, help="audio networks evaluated at once")
    pa.add_argument("--tasks", default="motor,audio,speech")
    pa.add_argument("--motor-data", default=None, help="motor data root (default $SNNBCI_MOTOR_DATA; on Oscar "
                    "$SNNBCI_OSCAR_MOTOR_DATA, via ladder/score_motor.sbatch)")
    pa.add_argument("--scores-only", action="store_true", help="write ladder/results/ladder_scores_<task>.csv and stop")
    a = pa.parse_args()
    fetched = Path(a.fetched or Path(env("SNNBCI_SNN_RUNS")) / "ladder_fetch")
    OUT.mkdir(parents=True, exist_ok=True)
    for task in a.tasks.split(","):
        print(f"== {task}", flush=True)
        oscar_motor = fetched / "snn-bci" / "ladder" / "results" / "ladder_scores_motor.csv"
        if task == "motor" and not a.motor_data and oscar_motor.is_file():
            pd.read_csv(oscar_motor, dtype={"seed": str}).to_csv(OUT / "ladder_scores_motor.csv", index=False)
            print(f"  scored on Oscar: {oscar_motor}")
            continue
        rows = {"motor": lambda: score_motor(fetched, a.motor_data), "audio": lambda: score_audio(fetched, a.jobs),
                "speech": lambda: score_speech(fetched)}[task]()
        if rows:
            pd.DataFrame(rows).to_csv(OUT / f"ladder_scores_{task}.csv", index=False)
    if a.scores_only:
        return
    parts = [pd.read_csv(OUT / f"ladder_scores_{t}.csv", dtype={"seed": str}) for t in TASKS
             if (OUT / f"ladder_scores_{t}.csv").is_file()]
    if not parts:
        sys.exit(f"nothing scored (run ladder/fetch_ladder.sh first; fetched: {fetched})")
    S = pd.concat(parts, ignore_index=True)
    S.to_csv(OUT / "ladder_scores.csv", index=False)
    g = summarize(S)
    g.to_csv(OUT / "ladder_summary.csv", index=False)
    pd.set_option("display.width", 160)
    print("\n" + g.round(3).to_string(index=False))
    figure(g, ROOT / "figures" / "figures" / "fig_ladder")


if __name__ == "__main__":
    main()
