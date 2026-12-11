"""
Score a full Speck validation run (the results/ folder of speck_full_validation.zip) exactly as the paper scores its
chip results, redraw the paper's result figures with it, and compare every chip number with the paper's.

    python3 chip/validate_full.py RESULTS [--out DIR] [--no-figures]

RESULTS is the results/ folder sent back from the Speck laptop (bash run.sh all): motor1/, motor2/, audio/, speech/,
bench/. Any experiment missing from it keeps the paper's values. Nothing outside --out is written: the figure
scripts run from a private copy of figures/ (OUT/work/figures) whose data are replaced, so the repository's figure
data and the stored final results are untouched.

What is done, per experiment (the same steps that made the paper's numbers):
    Motor (I)    each session's refitted readout (final_results/motor1_refit_soft, fitted to the chip model on
                 training trials) applied to the chip's recorded test spikes; the checkpoint is checked by md5
    Motor (II)   the refitted readout the chip run applied live (<session>.json: "refitted")
    audio        the refitted readout the chip run applied live (chip_refit.npy), scored per held-out utterance
    speech       the refitted readout (speck_r21/S3_results/W1) applied to the chip's spike counts, every test
                 sentence; phoneme error greedy and with the shared phoneme 5-gram, at the paper's settings
    power, time  the chip's power, rest power and rails, the host and CPU-decoder timings (bench/)
Then the paper's paired tests, number macros and result figures are rebuilt from the copy.

Output (--out, default RESULTS/../validation):
    comparison.csv        every chip number: paper, this run, difference
    paper_numbers.diff    the paper's number macros that change
    figures/              fig_results_fidelity, fig_results_latency, fig_results_energy (.pdf/.png) from this run
    work/                 the copy the figures were built in (its data/ holds every rebuilt table)
"""
import argparse
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def work_copy(out):
    """OUT/work: the repository's code by symlink, figures/ as a real copy without its rendered figures."""
    w = out / "work"
    if w.exists():
        shutil.rmtree(w)
    w.mkdir(parents=True)
    for p in REPO.iterdir():
        if p.name in ("figures", ".git", "__pycache__"):
            continue
        (w / p.name).symlink_to(p)
    shutil.copytree(REPO / "figures", w / "figures",
                    ignore=shutil.ignore_patterns("__pycache__", "figures", "*.pyc"))
    (w / "figures" / "figures").mkdir()
    return w / "figures"


def motor1(R, out, C4, WORKSPACE):
    """Motor (I): apply the stored refitted readouts to the new chip spikes -> out/motor1_refit/<session>_test.json."""
    sys.path.insert(0, str(REPO / "chip"))
    from motor_chip import refit_decode
    chip = R / "motor1" / "motor" / "final_v3_soft"
    refit = WORKSPACE / "final_results" / "motor1_refit_soft"
    dst = out / "motor1_refit"
    dst.mkdir(exist_ok=True)
    md5 = dict(l.split() for l in open(refit / "checkpoints.md5"))
    n = same = 0
    for f in sorted(refit.glob("*_readout.npz")):
        s = f.name[:-len("_readout.npz")]
        subj = s.split("_")[0]
        arr = chip / subj / "sessions" / f"{s}_arrays.npz"
        if not arr.is_file():
            continue
        z = np.load(arr)
        y, pred = z["y_true"].astype(np.float64), refit_decode(z["speck_counts"], f)
        ck = list(chip.glob(f"_speck_{subj}_x*/{s}/best_model_weights.pth"))
        ok = bool(ck) and hashlib.md5(open(ck[0], "rb").read()).hexdigest() == md5.get(s)
        cc = [float(np.corrcoef(pred[:, i], y[:, i])[0, 1]) for i in (0, 1)]
        json.dump(dict(session=s, same_checkpoint=ok, cc_x=cc[0], cc_y=cc[1],
                       rmse=float(np.mean(np.sqrt(((pred - y) ** 2).mean(0))))), open(dst / f"{s}_test.json", "w"))
        n, same = n + 1, same + ok
    if n == 0:
        print("  Motor (I): no sessions found; the paper's values are kept")
        return False
    if same < n:
        sys.exit(f"  Motor (I): {n - same} of {n} chip checkpoints differ from the paper's: not the final networks")
    C4.SPECK_VAL, C4.MOTOR1_REFIT = chip, dst
    print(f"  Motor (I): {n} sessions, refitted readout applied, checkpoints identical to the paper's")
    return True


def speech(R, out, C4, figdir):
    """Speech: the refitted readout on the chip's spike counts; greedy and 5-gram phoneme error per test sentence."""
    counts_f = R / "speech" / "chip_counts_full.npz"
    if not counts_f.is_file():
        print("  speech: no chip_counts_full.npz; the paper's values are kept")
        return False
    import torch
    import final_speech_r21s3 as FS                      # (from the copy: its constants, not its main)
    import collect_speech_lm as SL
    from ngram_lm import KneserNey, beam_decode
    sc, rr = FS.sc, FS.rr
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    with torch.no_grad():
        model, ck = sc.load_snn_model(str(FS.CKPT))
        S = list(ck["sessions"])
        blank = model.n_classes - 1
        ro = rr.Readout(model)
        ro.load_state_dict(torch.load(FS.REFIT))
        counts = np.load(counts_f)
        edits, logits, target = {}, {}, {}
        for p in FS.load_partitions(str(FS.DATA), S, "test", list(range(len(S)))):
            for i in range(len(p)):
                key = f"{p.session}/{i}"
                y = np.asarray(p.labels[i])
                n_out = len(sc.reference_logits(model, p.features[i], p.day_idx))
                lg = ro(ro.traces(torch.as_tensor(counts[key], dtype=torch.float32)[None]))[0].numpy()[:n_out]
                logits[key], target[key] = lg.astype(np.float64), list(y)
                edits[key] = FS.edit_distance(FS.greedy_decode(lg, blank), y)
    t = json.load(open(C4.PER_TRIAL))
    e = [float(edits[k]) for k in t["keys"]]
    t["SpeckChipR21S3"] = dict(per=sum(e) / sum(t["phonemes"]), edits=e, source="validation run")
    C4.PER_TRIAL = out / "perTrialPER_validation.json"
    json.dump(t, open(C4.PER_TRIAL, "w"))
    # the 5-gram: the same model and settings as the paper's (collect_speech_lm.py)
    keys = json.load(open(SL.KEYS))["keys"]
    sessions = sorted(x for x in os.listdir(SL.DATA) if (SL.DATA / x / "train.npz").is_file())
    scored = {tuple(int(x) for x in tt) for p in SL.load_partitions(str(SL.DATA), sessions, "test") for tt in p.labels}
    kept = [s for p in SL.load_partitions(str(SL.DATA), sessions, "train") for s in p.labels
            if tuple(int(x) for x in s) not in scored]
    lm_json = json.load(open(SL.RUNS["speck_lm"][1]))
    lm = KneserNey(kept, lm_json["order"])
    rows = []
    for k in keys:
        al, be = lm_json["chosen"][f"half{int(k.split('/')[1]) % 2}"]
        d = beam_decode(logits[k], lm, al, be, lm_json.get("beam", 32))
        rows.append(("speech", "sentence", k, "speck_lm", "per", FS.edit_distance(d, target[k]) / len(target[k])))
    f = figdir / "data" / "speech_lm_sentences.csv"
    old = pd.read_csv(f)
    pd.concat([old[old.decoder != "speck_lm"], pd.DataFrame(rows, columns=old.columns)]).to_csv(f, index=False)
    print(f"  speech: {len(edits)} test sentences; on the paper's 600: greedy {t['SpeckChipR21S3']['per']:.3f}, "
          f"with the 5-gram {np.mean([r[-1] for r in rows]):.3f} (mean per sentence)")
    return True


def compare(figdir, out):
    """Paper (the repository's figure data) against this run (the copy's): every chip number."""
    rows = []
    old_f = pd.read_csv(REPO / "figures" / "data" / "four_fidelity.csv")
    new_f = pd.read_csv(figdir / "data" / "four_fidelity.csv")
    for (exp, dec, met), name in {("motor1", "speck", "cc"): "Motor (I), velocity correlation, median",
                                  ("motor1", "speck", "rmse"): "Motor (I), RMSE (mm/s), median",
                                  ("motor2", "speck", "cc"): "Motor (II), velocity correlation, median",
                                  ("motor2", "speck", "rmse"): "Motor (II), RMSE (mm/s), median",
                                  ("audio", "speck", "band_r"): "Audio, mel-band correlation, median",
                                  ("speech", "speck", "per"): "Speech, phoneme error (greedy), median",
                                  ("speech", "speck_lm", "per"): "Speech, phoneme error with the 5-gram, median"}.items():
        q = lambda f: f[(f.experiment == exp) & (f.decoder == dec) & (f.metric == met)].value
        a, b = q(old_f), q(new_f)
        if len(a):
            rows.append((name, a.median(), b.median()))
            if exp == "speech":
                rows.append((name.replace("median", "pooled mean"), a.mean(), b.mean()))
    old_e = pd.read_csv(REPO / "figures" / "data" / "final_efficiency.csv")
    new_e = pd.read_csv(figdir / "data" / "final_efficiency.csv")
    for exp, name in (("motor", "Motor (I), monkey I"), ("motor_loco", "Motor (I), monkey L"), ("motor2", "Motor (II)"),
                      ("audio", "Audio"), ("speech", "Speech")):
        a = old_e[(old_e.experiment == exp) & (old_e.decoder == "speck")].iloc[0]
        b = new_e[(new_e.experiment == exp) & (new_e.decoder == "speck")].iloc[0]
        rows.append((f"{name}: chip power running (mW)", a.chip_mw, b.chip_mw))
        rows.append((f"{name}: chip power at rest (mW)", a.idle_mw, b.idle_mw))
        rows.append((f"{name}: processing time per output (ms)", a.processing_ms, b.processing_ms))
    df = pd.DataFrame(rows, columns=["quantity", "paper", "this_run"])
    df["difference"] = df.this_run - df.paper
    df.to_csv(out / "comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + df.round(4).to_string(index=False))
    a = (REPO / "figures" / "data" / "paper_numbers.tex").read_text().splitlines()
    b = (figdir / "data" / "paper_numbers.tex").read_text().splitlines()
    d = [l for l in difflib.unified_diff(a, b, "paper", "this run", lineterm="", n=0)]
    (out / "paper_numbers.diff").write_text("\n".join(d) + "\n")
    changed = [l for l in d if l.startswith("+\\")]
    print(f"\npaper number macros that change: {len(changed)}" + "".join(f"\n  {l[1:]}" for l in changed))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="the results/ folder from the Speck laptop")
    p.add_argument("--out", help="output folder (default: RESULTS/../validation)")
    p.add_argument("--no-figures", action="store_true", help="numbers only, no figures")
    a = p.parse_args()
    R = Path(a.results).expanduser().resolve()
    out = Path(a.out).expanduser().resolve() if a.out else R.parent / "validation"
    if not R.is_dir():
        sys.exit(f"no such folder: {R}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"results: {R}\noutput:  {out}\n")
    figdir = work_copy(out)
    sys.path.insert(0, str(figdir))
    os.environ.setdefault("MPLBACKEND", "Agg")
    from repo_paths import WORKSPACE
    import collect_final as CF
    import collect_four as C4
    import collect_audio_fidelity as CAF

    print("scoring the chip runs")
    motor1(R, out, C4, WORKSPACE)
    if (R / "motor2").is_dir() and list((R / "motor2").glob("sub-*.json")):
        C4.JENKINS_VAL = R / "motor2"
        print(f"  Motor (II): {len(list((R / 'motor2').glob('sub-*.json')))} sessions, refitted readout (applied live)")
    else:
        print("  Motor (II): not found; the paper's values are kept")
    if (R / "audio" / "audio").is_dir():
        CAF.AUDIO_SPECK_CHIP = R / "audio" / "audio"
        CAF.main()
        print("  audio: refitted readout (applied live), every held-out utterance")
    else:
        print("  audio: not found; the paper's values are kept")
    speech(R, out, C4, figdir)
    C4.main()
    if (R / "bench").is_dir() and (R / "speech" / "chip_full.json").is_file():
        CF.LATENCY = R
        if (R / "motor1" / "motor" / "final_v3_soft").is_dir():
            CF.MOTOR1_POWER = R / "motor1" / "motor" / "final_v3_soft"
        CF.efficiency().to_csv(figdir / "data" / "final_efficiency.csv", index=False)
        print("  power and timing: this run's chip power, rails and bench")
    else:
        print("  power and timing: bench/ or speech/chip_full.json missing; the paper's values are kept")

    print("\nrebuilding the paired tests, number macros" + ("" if a.no_figures else " and figures"))
    steps = ["stats_tests.py", "paper_numbers.py"] + ([] if a.no_figures else ["fig_results.py"])
    for s in steps:
        r = subprocess.run([sys.executable, s], cwd=figdir, capture_output=True, text=True,
                           env=dict(os.environ, MPLBACKEND="Agg"))
        if r.returncode:
            sys.exit(f"{s} failed:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    if not a.no_figures:
        (out / "figures").mkdir(exist_ok=True)
        for f in (figdir / "figures").glob("fig_results_*"):
            shutil.copy(f, out / "figures" / f.name)
    compare(figdir, out)
    print(f"\ndone: {out}/comparison.csv" + ("" if a.no_figures else f", {out}/figures/"))


if __name__ == "__main__":
    main()
