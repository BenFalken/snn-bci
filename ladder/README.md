# Component ladder

What each part of the two spiking designs contributes, measured the same way in every task. Every run starts from the
**final** recipe of its task and design and removes **one** component; the full recipe runs alongside at the same
reduced scale, so each comparison is like for like. (It replaces the build-up ladder of Supplementary Note 2, which
shows the order things were tried in rather than what each part is worth.)

| Design | Rungs (one component removed each) |
|---|---|
| LSNN | full, no recurrence, no adaptation, no synaptic filters, hard reset, last layer read only |
| Speck SNN | full, no delays (the present step only, same channels), hard reset (no membrane floor) |

| Task | Scale | Runs | Where |
|---|---|---|---|
| Motor (I) | 6 sessions of monkey I (3 NeuroBench), 1 seed, trained per session (no pretraining), checkpoint on the last 10% of training trials | 54 | Oscar CPU, `runs_motor.txt` |
| Audio | monkey N, 20-word cohort, seeds 1337 and 11, at most 30 epochs | 18 | Oscar CPU, `runs_audio.txt` |
| Speech | the speech trainer's 8 standard sessions, seed 42, 48 epochs | 9 | Oscar GPU, `speech/scripts/configs/ladder_speech.txt` |

The Speck SNNs are compared in software; the chip calibrations are measured on the final networks (Supplementary
Note 3). Task-specific training choices (motor pretraining, the audio frame-to-frame loss) belong to every rung's
recipe rather than being rungs themselves.

## Steps

1. Mac, once the audio LSNN arm is chosen (`figures/collect_final.AUDIO_LSNN_RUN`): `python3 ladder/make_ladder.py`,
   then `python3 ladder/dryrun_local.py <scratch dir>` (every motor and audio rung for one short epoch), commit, push.
2. Oscar: `cd ~/snn-bci && git pull && bash ladder/submit_ladder.sh`; progress `bash ladder/ladder_check.sh`.
3. Oscar, when the motor ladder is done (its test splits are only on Oscar): `sbatch ladder/score_motor.sbatch`
   -> `ladder/results/ladder_scores_motor.csv`.
4. Mac, your own Terminal (one Duo prompt): `bash ladder/fetch_ladder.sh` (networks, train logs, the speech logs of
   job `LADDER_SPEECH_JOB`, default 9943915, and the motor scores).
5. Mac: `python3 ladder/score_ladder.py` scores audio (band r and word ID per utterance, monkey N's test set, after
   streaming each network) and speech (greedy PER at the lowest test CTC loss), merges motor, and writes
   `ladder/results/ladder_{scores,summary}.csv` and `figures/figures/fig_ladder.pdf` (one panel per design; per task,
   the share of the full recipe's fidelity lost when each component is removed). Unfinished runs are scored from
   their best checkpoint so far and flagged `partial`.

**Audio LSNN hard reset (2026-12-02).** With the reset blocking the gradient (`reset=hard`), the audio LSNN's gradient
explodes (~1e17 on the first batch; r_valid ~ 0, 9951008_4/_13). Audio trains on 150-step chunks x 10 substeps with no
truncation; motor's short trials and speech's 100-step TBPTT stay bounded. The audio rung uses `reset=hard_grad`
instead: the same forward pass, with the gradient passed through the reset (-v x surrogate) as soft reset's is.
Resubmitted as array tasks 4 and 13 (see oscar_job_log). Say so in Supplementary Note 7.
