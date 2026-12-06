"""
How long must the host wait per chip step? (2026-12-03) The host loop sends a step's input events, sleeps a fixed wait,
then reads the spikes that have come out; spikes still in flight when it reads are counted in a later step. This runs
one deployed Speck SNN on TRAINING data (never test) at several waits and scores, without labels, how closely the chip
follows the network it should be running:

    agree_trained   correlation of the chip's decoded output (the trained host readout) with the trained network's own
                    output (the criterion that chose layer 1's threshold factor)
    agree_sim       ... with the same chip network simulated event by event in software (snndec.chip.simulate),
                    which has no timing at all: what an unlimited wait would give
    probes          with --probe-waits: the host polls the chip through each step and logs each spike's laptop
                    arrival and the chip's own timestamp; agreement with spikes binned by either clock, and the
                    transport delay (arrival minus the chip's time, offset by the fastest spike)
    stream          with --stream-ms: no wait at all. The host sends each step's events at the step's real time
                    (e.g. every 4 ms, as a BCI would), reads output continuously, and files each spike under its step
                    by the devkit's own timestamp (its stopwatch enabled; 2026-12-06: the earlier runs left it off,
                    so every timestamp read 0). Agreement with spikes filed by the chip's clock and, for comparison,
                    by the laptop's arrival time; each clock's constant offset is found by aligning per-step totals
                    with the simulated chip (no labels)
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


def probe(dev, ev, width, wait_s, poll_s=0.0001, drain_s=0.05):
    """The step loop with the host polling the chip all through each step's wait: every output spike's laptop arrival
    time and the chip's own timestamp (when it has one). Returns the write times (s), and per spike: arrival time (s),
    chip timestamp (us, or nan), neuron."""
    spike = dev.samna.speck2f.event.Spike
    last = dev.cores[-1]
    writes, arr, chip_ts, feat = np.zeros(len(ev)), [], [], []

    def take(now):
        for e in dev.output_sink.get_events():
            if isinstance(e, spike) and e.layer == last:
                arr.append(now); feat.append(e.feature)
                chip_ts.append(float(getattr(e, 'timestamp', np.nan)))
    t0 = time.perf_counter()
    frames = torch.as_tensor(ev, dtype=torch.float32)[:, None, :, None, None]
    for t, frame in enumerate(frames):
        if frame.sum() >= 1:
            dev.input_source.write(dev._events(frame, dev.cores[0]))
        writes[t] = time.perf_counter() - t0
        end = writes[t] + wait_s
        while True:
            now = time.perf_counter() - t0
            take(now)
            if now >= end:
                break
            if poll_s:
                time.sleep(poll_s)
    stop = time.perf_counter() - t0 + drain_s
    while time.perf_counter() - t0 < stop:
        take(time.perf_counter() - t0)
        time.sleep(0.001)
    loop_s = writes[-1] + wait_s
    return writes, np.array(arr), np.array(chip_ts), np.array(feat, int), loop_s


def bin_counts(times, feat, writes, width):
    """Spikes -> per-step counts, each spike in the last step written before its time."""
    step = np.clip(np.searchsorted(writes, times, side='right') - 1, 0, len(writes) - 1)
    c = np.zeros((len(writes), width))
    np.add.at(c, (step, feat), 1)
    return c


def stream(dev, ev, step_s, poll_s=5e-5, drain_s=0.1):
    """Real-time streaming, no wait: step t's events are written at t * step_s; output is read throughout. Returns per
    spike: laptop arrival (s since start), devkit timestamp (s since the stopwatch's reset at the start), neuron; and
    how many steps were written more than one step late."""
    spike = dev.samna.speck2f.event.Spike
    last = dev.cores[-1]
    sw = dev.device.get_stop_watch()
    sw.set_enable_value(True)
    arr, ts, feat = [], [], []

    def take():
        now = time.perf_counter() - t0
        for e in dev.output_sink.get_events():
            if isinstance(e, spike) and e.layer == last:
                arr.append(now); ts.append(float(getattr(e, 'timestamp', np.nan)) * 1e-6); feat.append(e.feature)
    frames = torch.as_tensor(ev, dtype=torch.float32)[:, None, :, None, None]
    dev.output_sink.get_events()
    sw.start(reset=True)
    t0 = time.perf_counter()
    late = 0
    for t, frame in enumerate(frames):
        due = t * step_s
        while time.perf_counter() - t0 < due:
            take()
            time.sleep(poll_s)
        late += (time.perf_counter() - t0) > due + step_s
        if frame.sum() >= 1:
            dev.input_source.write(dev._events(frame, dev.cores[0]))
    stop = time.perf_counter() - t0 + drain_s
    while time.perf_counter() - t0 < stop:
        take()
        time.sleep(0.001)
    return np.array(arr), np.array(ts), np.array(feat, int), int(late)


def grid_counts(times, feat, step_s, n, width):
    """Spikes -> per-step counts on a fixed time grid (step k covers [k, k+1) * step_s); spikes outside are dropped."""
    k = np.floor(times / step_s).astype(int)
    ok = (k >= 0) & (k < n)
    c = np.zeros((n, width))
    np.add.at(c, (k[ok], feat[ok]), 1)
    return c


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
    p.add_argument('--probe-waits', type=float, nargs='*', default=[], help='ms: also run the arrival probe at these '
                   "waits: each spike's laptop arrival time and chip timestamp; counts binned by either")
    p.add_argument('--stream-ms', type=float, nargs='*', default=[], help='ms per step: also run real-time streaming '
                   'with no wait, spikes filed by the devkit timestamp (e.g. 4 for motor and audio)')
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
        res['probes'] = []
        for w in a.probe_waits:
            dev = chip.Devkit(stacks[0][0], ev.shape[1], devkit=a.devkit, wait_time=w / 1e3)
            dev.reset()
            writes, arr, cts, feat, loop_s = probe(dev, ev, width, w / 1e3)
            dev.close()
            r = dict(wait_ms=w, ms_per_step=1e3 * loop_s / len(ev), spikes=int(len(arr)),
                     spike_ratio=float(len(arr) / max(sim.sum(), 1)))
            # by the laptop's clock: the step during which each spike arrived (what the lockstep loop does)
            host = bin_counts(arr, feat, writes, width)
            r.update(agree_trained_host=corr(decode(model, host)[skip:n], ref[skip:n]),
                     agree_sim_host=corr(decode(model, host)[skip:n], y_sim[skip:n]))
            # the delay, anchored to the simulation (no labels): the shift of the spikes' times that best lines their
            # per-step totals up with the simulated chip's
            tot = sim.sum(1)
            def align(times, shifts):
                best = max(((corr(bin_counts(times - d, feat_ok, writes, width).sum(1), tot), d) for d in shifts))
                return best[1], best[0]
            shifts = np.arange(0, 0.0201, 0.0001)
            feat_ok = feat
            d_host, r_host = align(arr, shifts)
            r.update(delay_ms_laptop_clock=1e3 * d_host, totals_r_laptop_clock=r_host)
            shifted = bin_counts(arr - d_host, feat, writes, width)
            r.update(agree_trained_shifted=corr(decode(model, shifted)[skip:n], ref[skip:n]),
                     agree_sim_shifted=corr(decode(model, shifted)[skip:n], y_sim[skip:n]))
            ok = np.isfinite(cts)
            r['chip_timestamps'] = bool(len(cts) and ok.mean() > 0.99 and np.ptp(cts[ok]) > 0)
            if r['chip_timestamps']:
                # the chip's own clock, on the laptop's time axis, then anchored the same way: what remains after the
                # alignment is the spread of the transport (arrival minus when the chip made the spike)
                tc = cts[ok] * 1e-6
                tc = tc - tc.min() + arr[ok].min()
                feat_ok = feat[ok]
                d_chip, r_chip = align(tc, shifts - 0.005)
                made = tc - d_chip
                chipb = bin_counts(made, feat_ok, writes, width)
                r.update(totals_r_chip_clock=r_chip, transport_ms=np.percentile(1e3 * (arr[ok] - made),
                                                                                  [5, 50, 95]).round(3).tolist(),
                         agree_trained_chipclock=corr(decode(model, chipb)[skip:n], ref[skip:n]),
                         agree_sim_chipclock=corr(decode(model, chipb)[skip:n], y_sim[skip:n]))
            res['probes'].append(r)
            print(f"  probe wait {w:5.2f} ms: {r['ms_per_step']:.2f} ms/step | laptop clock: vs trained "
                  f"{r['agree_trained_host']:.4f}, vs sim {r['agree_sim_host']:.4f}; delay {r['delay_ms_laptop_clock']:.1f}"
                  f" ms, shifted back: vs trained {r['agree_trained_shifted']:.4f}" +
                  (f" | chip clock: vs trained {r['agree_trained_chipclock']:.4f}, vs sim "
                   f"{r['agree_sim_chipclock']:.4f}; transport ms p5/50/95 {r['transport_ms']}"
                   if r['chip_timestamps'] else ' | no usable chip timestamps'), flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
        res['streams'] = []
        tot = sim.sum(1)
        for s_ms in a.stream_ms:
            step_s = s_ms / 1e3
            dev = chip.Devkit(stacks[0][0], ev.shape[1], devkit=a.devkit, wait_time=0.0)
            dev.reset()
            arr, ts, feat, late = stream(dev, ev, step_s)
            dev.close()
            r = dict(step_ms=s_ms, steps=len(ev), late_steps=late, spikes=int(len(arr)),
                     spike_ratio=float(len(arr) / max(sim.sum(), 1)))
            offsets = np.arange(-0.003, 0.0251, 0.0001)
            for clock, times in (('chip', ts), ('laptop', arr)):
                okc = np.isfinite(times)
                if clock == 'chip' and not (okc.mean() > 0.99 and np.ptp(times[okc]) > 0):
                    r['chip_timestamps'] = False
                    continue
                tt, ff = times[okc], feat[okc]
                best_r, d = max((corr(grid_counts(tt - d, ff, step_s, len(ev), width).sum(1), tot), d) for d in offsets)
                c = grid_counts(tt - d, ff, step_s, len(ev), width)
                y = decode(model, c)
                r.update({f'offset_ms_{clock}': round(1e3 * d, 2), f'totals_r_{clock}': best_r,
                          f'agree_trained_{clock}': corr(y[skip:n], ref[skip:n]),
                          f'agree_sim_{clock}': corr(y[skip:n], y_sim[skip:n]),
                          f'same_r_{clock}': corr(c[1:], sim[1:]), f'spill_r_{clock}': corr(c[1:], sim[:-1])})
            if r.get('chip_timestamps', True):
                r['chip_timestamps'] = True
                okc = np.isfinite(ts)
                r['arrival_minus_stamp_ms'] = np.percentile(1e3 * (arr[okc] - ts[okc]), [5, 50, 95]).round(3).tolist()
            res['streams'].append(r)
            print(f"  stream {s_ms:.1f} ms/step, no wait: {late} steps late | " +
                  (f"chip clock: vs trained {r['agree_trained_chip']:.4f}, vs sim {r['agree_sim_chip']:.4f} "
                   f"(offset {r['offset_ms_chip']} ms) | " if r['chip_timestamps'] else 'no chip timestamps | ') +
                  f"laptop clock: vs trained {r['agree_trained_laptop']:.4f}, vs sim {r['agree_sim_laptop']:.4f} "
                  f"(offset {r['offset_ms_laptop']} ms) | x{r['spike_ratio']:.2f} spikes", flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
