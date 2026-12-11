# Reproducing the paper: train, run, plot

A condensed path from the data to every model, result, figure and video. Each step names the script that does it;
its own header has the options. Steps marked **(Oscar)** submit Slurm jobs; **(Mac)** steps run on a workstation;
**(Speck laptop)** steps need the Speck2f development kit. Supplementary Note numbers are the final supplement's.

## 0. Setup (once)

```bash
git clone <snn-bci repository> && cd snn-bci
pip install -r requirements.txt                  # Python 3.13; samna only where the chip runs
bash external/mikko/build_all_images.sh          # audio reference decoders (Docker)
cp paths.yaml paths.local.yaml                   # then set the roots below to where the data live
python3 paths.py                                 # lists every root and whether it exists
```

The data used for the paper are in the shared Oscar folder `SNN_Speck_Shared_FINAL/` (copied from the project's scratch
space). Point the roots in `paths.local.yaml` at it:

| Root in `paths.local.yaml` | Shared folder | Holds |
|---|---|---|
| `oscar_scratch` | `SNN_Speck_Shared_FINAL/speechBCI_dryad` | speech data (`derived/snnData`), speech runs |
| `oscar_motor_data` | `SNN_Speck_Shared_FINAL/bfalkenb/data` | motor datasets, checkpoints, model caches |
| (job scripts' `ROOT`) | `SNN_Speck_Shared_FINAL/audio_final20_{Neil,Gomez}`, `audio_final20_data`, `audio_pipeline` | audio data and networks |
| (ladder) | `SNN_Speck_Shared_FINAL/ladder_{motor,audio}` | Supplementary Note 2 runs |
| (sizing) | `SNN_Speck_Shared_FINAL/speck_memory` | Supplementary Note 1 sweep |

On a workstation, `workspace:` is the folder holding the stored results (`final_results/`, `logits_final/`, ...) and
`auditory_data:` the audio cohorts. Raw-data sources are in the repository README, section 2.

## 1. Train every model from scratch

### Motor (I: monkeys I and L; II: monkey J)
```bash
cd motor/sbatch_scripts
bash train_all.sh                       # (Oscar) datasets, KF, WF, LSTM, QRNN, velocity scalers, LSNN pretraining
bash submit_val_reselect.sh             # (Oscar) the LSNN, fine-tuned per session, checkpoint chosen on validation
bash submit_speck_soft.sh               # (Oscar) the Speck SNN (soft reset, floor -3), per session
cd ../..
python3 chip/motor_l1_sweep.py ...      # (Mac) layer-1 threshold factor per session, no labels
                                        #       -> motor/speck_l1_factors_val_soft.txt
sbatch chip/motor1_soft_refit.sbatch    # (Oscar) Motor (I) readouts refitted to the chip model
sbatch chip/jenkins_soft_refit.sbatch   # (Oscar) the same for Motor (II)
```

### Audio (monkeys N and G, 20 words)
```bash
# (Mac) cohort from the raw recordings: audio/prepare_auditory_data.py, prepare_fine_bins.py,
#       build_word_dataset_daynorm.py (and again with --fine) -> ALLWORDS_VOCAB20_DAYNORM
cd audio && python3 run_auditory_experiment.py --subject Neil --region aSTG \
    --date ALLWORDS_VOCAB20_DAYNORM --all-decoders --epochs 100 --units 1024   # reference decoders; again for Gomez
cd ..
bash audio/speck/final20_upload.sh      # (Mac)   data to Oscar
bash audio/speck/final20_submit.sh      # (Oscar) the LSNN, both monkeys, 3 seeds
bash audio/speck/final20_eval.sh        # (Mac)   fetch and score
bash audio/speck/final20_speck.sh       # (Mac)   the Speck SNN: training, layer-1 factor and readout refit
```

### Speech (participant T12)
```bash
cd speech/scripts
sbatch rebuild_snndata.sbatch           # (Oscar) the Dryad release -> snnData
sbatch --export=ALL,BASE_DIR=$SNNBCI_OSCAR_SCRATCH,RUNS=configs/final_lsnn.txt,PACK=2 \
       --array=0-1 run_snn_configs.sbatch      # (Oscar) the LSNN, 3 seeds
bash submit_r21.sh                      # (Oscar) the Speck SNN (S3_soft_floor3: three networks, one chip)
python3 speech_chip.py --ckpt S3.pth --data-dir snnData --mode events --scales 1 1.5 2 3   # layer-1 factor (1.5)
python3 refit_readout.py spikes --ckpt S3.pth --data-dir snnData --out W1 --scale 1.5
python3 refit_readout.py fit    --ckpt S3.pth --data-dir snnData --out W1 --scale 1.5      # readout refit
```
Comparison decoders: the paper RNN is the authors' release (`external/willett_speechBCI`, scored by
`speech/analysis/run_compare.sbatch`); the LSTM, GRU, Kalman and Wiener filters train through `ann_controls.py`
(options in its header), and `dump_linear_logits.py` saves the linear filters' logits for the 5-gram.

### Component ablations (Supplementary Note 2)
`ladder/README.md`, steps 1–5 (`make_ladder.py` → `submit_ladder.sh` on Oscar → `score_motor.sbatch` →
`fetch_ladder.sh` → `score_ladder.py`).

## 2. Run inference

**CPU decoders and scores** (Mac): motor `bash motor/final_val.sh` (from the validation-selected checkpoints); audio
`cd figures && python3 collect_audio_fidelity.py`; speech logits `speech/scripts/run_per_trial_logits.sbatch`, then the
phoneme 5-gram on every decoder:
```bash
python3 speech/scripts/ngram_lm.py --logits X_logits.npz --data-dir snnData \
    --keys perTrialPER_final_v2c.json --order 5 --beam 32 --out X.json
```

**Speck SNNs on the chip** (Speck laptop): one self-contained bundle runs every experiment on its full test data,
with power and timing:
```bash
BUNDLE_NAME=speck_full_validation MOTOR_DATA=<speck_per_session/data> bash chip/make_latency_bundle.sh   # (Mac)
unzip speck_full_validation.zip && cd speck_full_validation                                              # (laptop)
bash run.sh check && bash run.sh all                                                                     # ~6 h
```
Then, back on the Mac, score it as the paper does and compare with the paper's numbers:
```bash
python3 chip/validate_full.py path/to/results      # -> validation/comparison.csv, validation/figures/
```
Details: `docs/speck_validation.md`.

## 3. Figures, tables and videos

All from stored results, in `figures/` (outputs in `figures/figures/`):
```bash
cd figures
python3 collect_four.py && python3 collect_final.py && python3 collect_speech_lm.py && python3 collect_speck_ops.py
python3 stats_tests.py && python3 paper_numbers.py   # paired tests (Supp. Note 6) and every number the paper quotes
```

| Paper item | Command (from `figures/`) |
|---|---|
| Fig. 1, tasks (hand-sketched page; data overlay only) | `python3 fig_tasks_overlay.py` |
| Fig. 2, LSNN design | `python3 fig_lsnn_design.py` |
| Fig. 3, Speck SNN design | `python3 fig_speck_design.py` |
| Figs. 4–6, fidelity, latency, energy | `python3 fig_results.py` |
| Fig. S1, timescales and input budget | `python3 collect_lag_tuning.py && python3 collect_linear_profile.py && python3 fig_sizing.py` |
| Fig. S2, component ablations | `python3 ../ladder/score_ladder.py` (not `fig_ladder.py`, which is an older figure) |
| Fig. S3, speech errors by type | `python3 collect_speech_errors.py && python3 fig_speech_errors.py` |
| Fig. S4, channel scaling | `python3 fig_channel_scaling.py` |
| Supplementary tables | in the supplement's source; their numbers from `paper_numbers.py`, `stats_tests.py` (paired tests) and `collect_final.py` (power, timing) |
| Videos 1, 2: motor | `python3 video_motor.py` (options in its header) |
| Videos 3, 4, 6: audio | `python3 video_audio_words.py --all --within --subject Neil` (and Gomez; Video 6's command in its header) |
| Video 5: speech | `python3 video_speech.py` |

## Notes

- **Expected differences:** retraining on another machine matches the stored results to about 0.1% (PyTorch builds
  differ). Chip runs of the same network differ by under 0.005 in every fidelity median.
- **Parity check:** `python3 tests/test_parity.py` confirms that `snndec` reproduces every final checkpoint's outputs.
- **Exact cluster code:** the git tags `as-assembled` and `pre-cleanup-2026-12-01` keep the code exactly as it trained
  the final networks, and every exploratory round.
