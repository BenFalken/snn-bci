# Reproducing the Speck SNN results and figures

Two parts: run the chip networks on the Speck laptop, then score the results and draw the figures on the analysis
machine. Nothing in either part changes the paper's stored results.

## Part A: on the Speck laptop (about 6 h)

**Needs:** a Speck2f development kit on USB; Linux; Python with torch, sinabs (3.0.3), samna (0.42.1), numpy and
pyyaml (the lab's conda environment `speck`).

1. Copy `speck_full_validation.zip` to the laptop and unpack it:
   ```bash
   unzip speck_full_validation.zip && cd speck_full_validation
   conda activate speck
   ```
2. Check the setup:
   ```bash
   bash run.sh check
   ```
   It should list the devkit, print the package versions and say `RAPL: readable`. If not, run the `sudo chmod`
   line it prints (the CPU energy benchmark needs it).
3. Keep the laptop awake (lid open, or `sudo systemctl mask sleep.target`) and close anything else using the devkit.
4. Run everything:
   ```bash
   bash run.sh all
   ```
   In order: the devkit's round-trip test, the CPU benchmark, then Motor (II), audio, speech and Motor (I) on the
   chip, each on its full test data. Progress is logged to `results/run.log`. If one step fails, rerun only that step
   (`bash run.sh check | roundtrip | bench | motor2 | audio | speech | motor1`).
5. Copy the whole `results/` folder to the analysis machine.

## Part B: on the analysis machine (a few minutes)

**Needs:** this repository; the project workspace with the stored results, named in `paths.yaml` (on another
machine, copy `paths.yaml` to `paths.local.yaml` and set `workspace:`); Python 3 with numpy, pandas, matplotlib,
torch and sinabs.

```bash
python3 chip/validate_full.py path/to/results
```

It scores the chip runs exactly as the paper does (each network's refitted readout; speech greedy and with the
phoneme 5-gram), rebuilds the paired tests, number macros and result figures from them, and compares every chip
number with the paper's. Output, next to `results/` in `validation/` (or `--out DIR`):

| File | What |
|---|---|
| `comparison.csv` | every chip number: paper, this run, difference (also printed) |
| `paper_numbers.diff` | the paper's number macros that this run would change |
| `figures/fig_results_{fidelity,latency,energy}.pdf` | the paper's result figures, drawn from this run |
| `work/figures/data/` | every rebuilt table |

`--no-figures` gives the numbers only. An experiment missing from `results/` keeps the paper's values.

Expect small differences between runs of the same networks on the chip (on 2026-12-11, two earlier runs scored
within 0.004 of the paper on every fidelity median).
