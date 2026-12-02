"""
The final results tables, from the final runs only: data/final_fidelity.csv and data/final_efficiency.csv.
(collect_fidelity.py / collect_efficiency.py hold the earlier, estimate-based tables and are left as they were.)

Fidelity, one row per (experiment, group, session, decoder, metric), each experiment in its native metric:

    motor    velocity correlation (cc, mean of x and y) and RMSE, per session; groups indy, loco
    jenkins  the same for monkey J (192 channels, its own experiment: denser input and a different Speck SNN)
             (final_v2/<subject>/combined_metrics.json: every decoder, the Speck SNN scored on the chip at a 3 ms wait
             with each session's layer 1 factor, chosen without labels on training data)
    audio    band r and spectral match within each held-out word (rho_word: sound frames only), every final decoder on
             the 20-word cohort of monkeys N and G (AUDIO_* below); the spiking decoders' 3 seeds averaged per word
    speech   phoneme error per session, greedy, no language model (decoderComparison_final.json); the Speck SNN is
             round 17's S3 (top 128 channels x 4 delays, chosen 2026-11-16 for the 4-delay structure the other
             Speck SNNs share) on the chip at layer 1 x2.5 (speech_speck/results/S3/chip.json), S3 in software as
             speck_float (torch_test.json). Round 16's R3 is no longer used.
             Kalman and Wiener filters are left out of speech: they do not decode phonemes and are no reference.

Efficiency, one row per (experiment, decoder), every CPU decoder measured in ONE run on the Speck laptop
(chip/final_bench.py: one thread, one output at a time, PyTorch/NumPy, Intel RAPL package
energy minus the idle power measured before and after):

    latency_ms     median compute time per output
    energy_uj      energy per output (CPU decoders: RAPL, idle subtracted; Speck SNN: chip + host, below)
    chip_uj        the Speck chip's own energy per output, from the devkit's power monitor
    host_uj        the host's share for the Speck SNN (input buffer, delays, readout) under RAPL
    interval_ms    the time between outputs: the real-time budget

    The Kalman filter is timed at its steady state (kf; the full recursion, kf_full, is kept as a column): its gain
    converges within the first second, so a deployed filter runs x <- A x + K (z - H x).
"""

from repo_paths import WORKSPACE  # noqa: E402  (the repository's paths.yaml)
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from collect_fidelity import AUDIO, SAMPLES_BEFORE, WORDS, sound_frames, spectral_r

HERE = Path(__file__).parent
DL = WORKSPACE
MOTOR = DL / "final_v2"
FINAL = DL / "final_results"
SPEECH = DL / "speechBCI-main/figures/inference_final/decoderComparison_final.json"
BENCH = DL / "results_final_batch/final_bench.json"
# 2026-11-26: the final speech Speck SNN is round 21 S3 (V2+C's three networks on one chip, soft reset, membrane floor
# -3; final_speech_r21s3.py). Round 20 V2+C (hard reset; final_results/speech_v2c, final_speech_v2c.py) was until then.
SPEECH_S3 = DL / "final_results/speech_r21s3"
SPEECH_CHIP = SPEECH_S3 / "chip.json"
# 2026-11-27: Motor (I)'s Speck SNNs are the soft-reset ones (speck_deploy_motor_soft.zip on the devkit). The hard-reset
# run: results_snn_bci_laptop_final/motor/final_v3. 2026-11-28: monkey J's too (JENKINS_CHIP: speck_deploy_jenkins_soft.zip
# on the devkit; hard reset, results_deploy_jenkins_val, until then).
MOTOR_SPECK = DL / "results_motor_soft/motor/final_v3_soft"
JENKINS_CHIP = DL / "results_jenkins_soft"            # Motor (II) Speck SNNs on the devkit: <session>.json, _arrays.npz
# ---- audio: the FINAL decoders (2026-12-01), every one trained on the 20-word cohort (Heelan et al.'s vocabulary;
# the novel words bloop, pop and goop dropped), 3 seeds for the spiking decoders. Every audio script reads these.
#   reference decoders  the cohort's own pipeline folder (audio/run_auditory_experiment.py): <decoder>_predict_<split>.npy
#   LSNN                audio/speck/runs_final20_lsnn.txt on Oscar (WLT stopped on the full objective; F20S, or F20RS
#                       with lighter regularization if it wins validation word ID), scored by audio/speck/final20_eval.sh
#   Speck SNN           audio/speck/runs_final20_speck.txt (FS3: soft reset, membrane floor -3), calibrated by
#                       audio/speck/final20_speck.sh, run on the devkit (chip/make_deploy_bundle_audio.sh)
AUDIO_COHORT = "ALLWORDS_VOCAB20_DAYNORM"
AUDIO_RUNS = "audio_final20"                             # networks: $SNNBCI_SNN_RUNS/<this>_<monkey>/<run>_<seed>/best.pt
AUDIO_OUT = FINAL / "audio_final20"                      # scores and calibration: <monkey>_<run>_<seed>/
AUDIO_LSNN_ARMS = ("F20S", "F20RS")                      # the two LSNN arms; the chosen one is AUDIO_LSNN_RUN
AUDIO_LSNN_RUN = "F20S"                                  # chosen 2026-12-02: ties F20RS on validation word ID, leads on band r
AUDIO_SPECK_RUN = "F20_FS3"
AUDIO_SPECK_CHIP = DL / "results_audio_final20" / "audio"   # devkit results: <monkey>_<run>_<seed>.json, preds_<...>/
AUDIO_SPECK_TAG = AUDIO_SPECK_RUN


def audio_pipeline(monkey):
    from repo_paths import AUDITORY_DATA
    return Path(AUDITORY_DATA) / monkey / "aSTG" / AUDIO_COHORT / "pipeline"


def audio_ckpt(run, monkey, seed):
    from repo_paths import SNN_RUNS
    return Path(SNN_RUNS) / f"{AUDIO_RUNS}_{monkey}" / f"{run}_{seed}" / "best.pt"


def audio_lsnn_preds(monkey, seed, split="test", run=None):
    """The LSNN's predictions, streamed over the whole recording (snndec.evaluate)."""
    return AUDIO_OUT / f"{monkey}_{run or AUDIO_LSNN_RUN}_{seed}" / "preds" / f"{split}.npy"


def audio_speck_model_preds(monkey, seed, split="test"):
    """The Speck SNN in the chip model, readout refitted (calibration; the chip itself runs only on test)."""
    return AUDIO_OUT / f"{monkey}_{AUDIO_SPECK_RUN}_{seed}" / "refit" / \
        f"preds_event_refit{'' if split == 'test' else '_valid'}.npy"


def audio_speck_chip_preds(monkey, seed):
    """The Speck SNN on the devkit, readout refitted, test split."""
    return AUDIO_SPECK_CHIP / f"preds_{monkey}_{AUDIO_SPECK_TAG}_{seed}" / monkey / "chip_refit.npy"

MOTOR_NAMES = {"kf": "kf", "wf": "wf", "lstm": "lstm", "qrnn": "qrnn", "snn": "lsnn", "speck": "speck"}
AUDIO_NAMES = {"kalman_filter": "kf", "wiener_filter": "wf", "lstm_rnn": "lstm", "lsnn": "lsnn", "gru_rnn": "gru",
               "dense_nn": "dense_nn", "simple_rnn": "simple_rnn", "wiener_cascade": "wiener_cascade"}
AUDIO_SEEDS = ["s11", "s1337", "s99"]
SPEECH_NAMES = {"LSTM96": "lstm", "LSNN": "lsnn", "GRU96": "gru", "RNN": "paper_rnn", "DelayNet": "delaynet"}
BENCH_NAMES = {"kf": "kf", "wf": "wf", "lstm": "lstm", "qrnn": "qrnn", "lsnn": "lsnn", "gru": "gru",
               "dense_nn": "dense_nn", "simple_rnn": "simple_rnn", "wiener_cascade": "wiener_cascade",
               "paper_rnn": "paper_rnn", "kalman": "kf", "wiener": "wf"}


def motor_rows():
    rows = []
    for subj in ("indy", "loco", "jenkins"):
        m = json.load(open(MOTOR / subj / "combined_metrics.json"))
        for session, decs in m.items():
            for k, v in decs.items():
                if k in MOTOR_NAMES and v:
                    exp = "jenkins" if subj == "jenkins" else "motor"
                    rows.append((exp, subj, session, MOTOR_NAMES[k], "cc", (v["cc_x"] + v["cc_y"]) / 2))
                    rows.append((exp, subj, session, MOTOR_NAMES[k], "rmse", v["rmse"]))
    return rows


def audio_rows():
    """Spectral match per held-out word (sound frames only) and band r, every final audio decoder, both monkeys
    (collect_audio_fidelity.rows_for; the spiking decoders' 3 seeds averaged per word)."""
    from collect_audio_fidelity import rows_for
    return [("audio", m.lower(), uid, d, metric, v)
            for m in ("Neil", "Gomez") for m_, uid, _, d, br, rw in rows_for(m)
            for metric, v in (("band_r", br), ("rho_word", rw))]


def speech_rows():
    s = json.load(open(SPEECH))
    rows = [("speech", "t12", session, d, "per", v)
            for k, d in SPEECH_NAMES.items() for session, v in s[k]["per_session"].items()]
    chip = next(iter(json.load(open(SPEECH_S3 / "chip_refit.json"))["results"].values()))["per_session"]
    soft = next(iter(json.load(open(SPEECH_S3 / "torch_test.json"))["results"].values()))["per_session"]
    rows += [("speech", "t12", session, "speck", "per", v) for session, v in chip.items()]
    rows += [("speech", "t12", session, "speck_float", "per", v) for session, v in soft.items() if session in chip]
    return rows


def efficiency():
    B = json.load(open(BENCH))["results"]
    # the final speech network's own host share (laptop, RAPL): V2+C once measured, else V2's (2026-11-17)
    v2c = DL / "results_bench_v2c/speech_V2C_host.json"
    v2 = v2c if v2c.is_file() else DL / "results_speck_deploy/bench/speech_V2_host.json"
    if v2.is_file():
        B["speech/speck_host"] = json.load(open(v2))["results"]["speech/speck_host"]
    # 2026-11-23: the audio decoders re-measured in one session, twice (chip/final_bench.py --only audio --seconds 10 on the
    # Speck laptop, incl. the 4 ms networks), averaged; the paper's audio LSNN and Speck host are now the 4 ms ones
    runs = sorted(DL.glob("*/bench_audio_all_run*.json")) + sorted(DL.glob("*/results/bench_audio_all_run*.json"))
    if runs:
        R = [json.load(open(f))["results"] for f in runs]
        B = {k: v for k, v in B.items() if not k.startswith("audio/")}
        for key in R[0]:
            if all(key in r for r in R):
                B[key] = {**R[0][key], **{q: float(np.mean([r[key][q] for r in R]))
                                          for q in ("median_ms", "p95_ms", "energy_uj", "energy_raw_uj", "power_w")}}
        for new, old in (("audio/lsnn4", "audio/lsnn"), ("audio/speck_host4", "audio/speck_host")):
            if new in B:
                B[old.replace("audio/", "audio_40/")] = B.pop(old)       # the 40 ms versions, kept aside (not plotted)
                B[old] = B.pop(new)
        B = {k: v for k, v in B.items() if not k.startswith("audio_40/")}
        print(f"audio latency/energy: mean of {len(runs)} benchmark runs ({', '.join(f.name for f in runs)})")
    out = []
    for key, r in B.items():
        exp, dec = key.split("/")
        if dec in ("kf_full", "speck_host"):
            continue
        if exp == "speech" and dec in ("kalman", "wiener"):
            continue
        out.append(dict(experiment=exp, decoder=BENCH_NAMES[dec], latency_ms=r["median_ms"],
                        latency_p95_ms=r["p95_ms"], energy_uj=r["energy_uj"], interval_ms=r["interval_ms"],
                        measured_by="laptop CPU (RAPL, idle subtracted)",
                        kf_full_ms=B.get(f"{exp}/kf_full", {}).get("median_ms") if dec == "kf" else np.nan))
    # the Speck SNN: the chip (devkit power monitor; time per output = the host loop's wall time, waits included)
    # plus the host's share under RAPL
    chips = {}
    for subj, exp in (("indy", "motor"), ("loco", "motor_loco"), ("jenkins", "motor_jenkins"),
                      ("jenkins_m1", "motor2")):
        val = MOTOR_SPECK / subj / "efficiency_summary.json"   # validation-selected
        e = json.load(open(val if val.is_file() else MOTOR / subj / "efficiency_summary.json"))["laptop"]["speck"]
        chips[exp] = (1e3 * e["latency_s"], 1e6 * e["energy_j"], 1e3 * e["power_w"])
    # the audio Speck SNN (AUDIO_SPECK_TAG, real 4 ms spikes) on the devkit, both monkeys, 3 seeds each
    a = [v for f in sorted(AUDIO_SPECK_CHIP.glob(f"*_{AUDIO_SPECK_TAG}_*.json")) for v in json.load(open(f)).values()]
    chips["audio"] = (np.mean([v["latency_output_ms"] for v in a]), np.mean([v["energy_output_uj"] for v in a]),
                      np.mean([v["power_mw"] for v in a]))
    # Motor (II)'s validation-selected Speck SNNs on the devkit (JENKINS_CHIP): the chip loop's time per 4 ms step, and
    # its mean power x that time
    jv = [json.load(open(f)) for f in sorted(JENKINS_CHIP.glob("sub-Jenkins_*.json"))]
    if jv:
        ms = float(np.mean([j["ms_per_step"] for j in jv]))
        mw = float(np.mean([j["power_mw"] for j in jv]))
        chips["motor2"] = (ms, mw * ms, mw)
    c = json.load(open(SPEECH_CHIP))["chip"]
    # the same rule as every other decoder: energy while computing the output = the chip's mean power over its loop x
    # the loop time per output (4 bins); not power x the whole 80 ms interval (speech_chip.py's
    # energy_uj_per_output_80ms), which billed speech alone for idle time
    chips["speech"] = (4 * c["ms_per_bin"], c["power_mw"] * 4 * c["ms_per_bin"], c["power_mw"])
    for exp, (lat, chip_uj, mw) in chips.items():
        bench_exp = "motor" if exp in ("motor_loco", "motor2") else exp
        host = B[f"{bench_exp}/speck_host"]
        out.append(dict(experiment=exp, decoder="speck", latency_ms=lat + host["median_ms"], chip_ms=lat,
                        energy_uj=chip_uj + host["energy_uj"], chip_uj=chip_uj, host_uj=host["energy_uj"],
                        chip_mw=mw, interval_ms=host["interval_ms"], measured_by="Speck chip + host CPU (RAPL)"))
    df = pd.DataFrame(out)
    # loco and Jenkins's M1 array (motor2) use the indy-sized CPU decoders (same architectures, same 96 channels);
    # their Speck chips are their own runs
    same = df[(df.experiment == "motor") & (df.decoder != "speck")]
    df = pd.concat([df, same.assign(experiment="motor_loco"), same.assign(experiment="motor2")], ignore_index=True)
    df["power_mw"] = df.energy_uj / df.interval_ms
    return df


def main():
    rows = motor_rows() + audio_rows() + speech_rows()
    fid = pd.DataFrame(rows, columns=["experiment", "group", "session", "decoder", "metric", "value"])
    fid.to_csv(HERE / "data" / "final_fidelity.csv", index=False)
    eff = efficiency()
    eff.to_csv(HERE / "data" / "final_efficiency.csv", index=False)
    pd.set_option("display.width", 200)
    print(fid.groupby(["experiment", "group", "metric", "decoder"]).value.agg(["count", "mean", "median"])
          .round(3).to_string())
    print(eff[["experiment", "decoder", "latency_ms", "interval_ms", "energy_uj", "chip_uj", "host_uj", "power_mw"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
