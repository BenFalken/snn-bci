# Audio development rounds

How the final audio decoders were arrived at. Every round here ran on the earlier 23-word cohort
(`ALLWORDS_NOVEL_DAYNORM`: the 20 words plus the novel bloop, pop and goop); the final decoders were retrained on the
20-word cohort by the scripts one folder up (`final20_*`). The supplementary comparisons cite these rounds; their
numbers come from these runs, not from the final ones. Run any of them from the repository root, as its header says.

| Round | What it tested | Scripts | Outcome |
|---|---|---|---|
| P5 | Speck SNN on 40 ms counts, the first deployed audio network; reference decoders on the expanded cohort | `run_novel.sh`, `calibrate_novel.sh`, `runs_lsnn.txt`, `runs_speck.txt`, `runs_speck_P5.txt` | superseded by 4 ms spikes |
| Two networks | the speech layout (two networks on one chip) for audio | `run_two.sh`, `runs_speck_two*.txt`, `summarize_two.py`, `make_two_bundle.sh` | not adopted |
| 96 channels | wider chip input (all 96 channels, more delays) on 40 ms counts | `explore_96ch.sh`, `explore_96ch_summary.py`, `runs_speck_explore96.txt` | not adopted |
| Next-generation Speck | larger networks than one chip holds | `ng_scaling.sh`, `ng_summary.py`, `runs_speck_ng.txt` | reported as a what-if |
| Spike timing (FT1, LS0/LS1) | real 4 ms threshold crossings for the Speck SNN and the LSNN | `fine_timing.sh`, `fine_timing_summary.py`, `runs_fine_timing.txt`; readout decay: `fine_readout_tau.sh`, `fine_readout_tau_summary.py` | adopted (4 ms input) |
| Soft reset (FS3) | soft reset and a membrane floor of -3 for the Speck SNN | `fine_soft.sh`, `fine_soft_summary.py`, `runs_fine_soft.txt` | adopted (the final Speck recipe) |
| W | LSNN: frame-to-frame loss, longer synapses, no adaptation; Speck: frame-to-frame loss | `runs_intel.txt`, `intel_upload.sh`, `submit_intel.sh` (Oscar), `intel_eval.sh` | WLT adopted |
| X | LSNN on WLT: stopping on the full objective, width, lighter regularization, faster adaptation | `runs_intel2.txt` (same scripts) | stopping rule and lighter regularization carried into the final arms |
| Y | Speck: all 96 channels with 5 delays (centred, spread), stopping on the full objective | `runs_intel3.txt`, `speck_y.sh` | none beat FS3 |

Decisions throughout: a variant was adopted only if it beat the current recipe on validation (word identification for
rounds W-Y, both monkeys, band r no more than 0.01 lower); test scores were reported either way.
