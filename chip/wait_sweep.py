"""
How long must the host wait per chip step? (2026-12-03) The host loop sends a step's input events, sleeps a fixed wait,
then reads the spikes that have come out; spikes still in flight when it reads are counted in a later step. This runs
one deployed Speck SNN on TRAINING data (never test) at several waits and scores, without labels, how closely the chip
follows the network it should be running:

    agree_trained   correlation of the chip's decoded output (the trained host readout) with the trained network's own
                    output (the criterion that chose layer 1's threshold factor)
    agree_sim       ... with the same chip network simulated event by event in software (snndec.chip.simulate),
                    which has no timing at all: what an unlimited wait would give
    spill_r         correlation of the chip's last-layer spike counts with the simulation's ONE STEP EARLIER, against
                    same_r at the same step: a late spike raises spill_r
    spike_ratio     the chip's last-layer spikes / the simulation's
    ms_per_step, power_mw

The first wait is run again at the end, to show run-to-run noise.

    python chip/wait_sweep.py motor --session DIR --ckpt CKPT --scalers velocity_scalers.json --scale K --out x.json
    python chip/wait_sweep.py audio --pipeline DIR --ckpt CKPT --scale K --out x.json
        [--waits 3 0 0.25 0.5 1 1.5 2 3] (ms) [--max-steps 10000] [--nochip: the simulation only, a dry run]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snndec import chip, data  # noqa: E402
from snndec.convert import load  # noqa: E402


@torch.no_grad()
def decode(model, counts):
    """The trained host readout over the last layer's spikes, one row per chip step -> one output per model output."""
    st = model.readout.init_state(1, 'cpu')
    out = torch.stack([model.readout.step(torch.as_tensor(c, dtype=torch.float32)[None], st)[0] for c in counts])
    k = getattr(model, 'out_every', 1)
    return out[k - 1::k].numpy()


@torch.no_grad()
def motor_input(a, model):
    """Training trials, in order, until max_steps: chip events and the trained network's output (per trial, as the
    chip runs them back to back)."""
    ev, ref = [], []
    for t in data.motor_split(a.session, 'train', a.scalers):
        y = model(torch.as_tensor(t.x)[None])
        ev.append(chip.chip_events(model, model.input_events[0].numpy()))
        ref.append(np.asarray(y[0] if isinstance(y, torch.Tensor) else y[0][0]))
        if sum(len(e) for e in ev) >= a.max_steps:
            break
    return np.concatenate(ev), np.concatenate(ref)


@torch.no_grad()
def audio_input(a, model, info):
    """A stretch of the training recording (after 1 s from rest), max_steps chip steps."""
    from snndec.evaluate import recording_file
    rec, W, n = data.audio_recording(a.pipeline, recording_file(info))
    if info.get('channels') is not None:
        rec = rec[:, list(info['channels'])]
    frames = a.max_steps // model.out_every + 25
    seg = torch.as_tensor(rec[W - 1:W - 1 + frames])[None]
    ref = model(seg)[0].numpy()
    ev = chip.chip_events(model, model.input_events[0].numpy())
    return ev, ref


def corr(x, y):
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float('nan')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task', choices=['motor', 'audio'])
    p.add_argument('--session'), p.add_argument('--scalers'), p.add_argument('--pipeline')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--scale', type=float, required=True, help="layer 1's threshold factor (as deployed)")
    p.add_argument('--waits', type=float, nargs='+', default=[3, 0, 0.25, 0.5, 1, 1.5, 2, 3], help='ms')
    p.add_argument('--max-steps', type=int, default=10000)
    p.add_argument('--settle', type=float, default=2.0)
    p.add_argument('--devkit', default='speck2fdevkit:0')
    p.add_argument('--nochip', action='store_true')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    model, info = load(a.ckpt)
    model.eval()
    ev, ref = motor_input(a, model) if a.task == 'motor' else audio_input(a, model, info)
    skip = 25 if a.task == 'audio' else 0                 # audio: score after 1 s, as the chip starts from rest
    width = model.layers[-1].width
    sim = chip.simulate(model, ev, a.scale)
    y_sim = decode(model, sim)
    n = min(len(y_sim), len(ref))
    res = {'task': a.task, 'ckpt': a.ckpt, 'scale': a.scale, 'steps': len(ev), 'split': 'train',
           'input_events_per_step': float(ev.sum(1).mean()), 'sim_spikes_per_step': float(sim.sum(1).mean()),
           'agree_trained_sim': corr(y_sim[skip:n], ref[skip:n]), 'runs': []}
    print(f"{os.path.basename(a.ckpt.rstrip('/'))}: {len(ev)} steps; simulation agrees with the trained network "
          f"r = {res['agree_trained_sim']:.4f}", flush=True)
    if not a.nochip:
        stacks = chip.branch_stacks(model, a.scale)
        assert len(stacks) == 1, 'one network per chip here'
        chip.RESET_SETTLE_S = a.settle
        for w in a.waits:
            dev = chip.Devkit(stacks[0][0], ev.shape[1], devkit=a.devkit, wait_time=w / 1e3)
            dev.reset()
            counts, loop_s, power_w, _ = dev.run(ev, width)
            dev.close()
            y = decode(model, counts)
            r = dict(wait_ms=w, ms_per_step=1e3 * loop_s / len(ev), power_mw=1e3 * power_w,
                     agree_trained=corr(y[skip:n], ref[skip:n]), agree_sim=corr(y[skip:n], y_sim[skip:n]),
                     same_r=corr(counts[1:], sim[1:]), spill_r=corr(counts[1:], sim[:-1]),
                     spike_ratio=float(counts.sum() / max(sim.sum(), 1)))
            res['runs'].append(r)
            print(f"  wait {w:5.2f} ms: {r['ms_per_step']:.2f} ms/step | vs trained {r['agree_trained']:.4f}, vs sim "
                  f"{r['agree_sim']:.4f} | spikes same step r {r['same_r']:.3f}, one step late r {r['spill_r']:.3f}, "
                  f"x{r['spike_ratio']:.2f} | {r['power_mw']:.2f} mW", flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
