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
3. Mac, when done: fetch, score each run on its test split in the task's own metric, and draw the figure (one panel
   per design; rows the components; per task the share of the full network's fidelity lost). The scoring script is
   written once the runs are in.
