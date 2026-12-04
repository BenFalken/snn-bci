"""
Round-trip delay of the Speck2f devkit setup (2026-12-04): how long from the laptop writing one input event to the
laptop seeing the output spike it causes, and how much of that is the chip.

A relay network does no decoding: input line 0 drives neuron 0 of every layer in turn (weight above threshold, hard
reset), so one input event makes exactly one output spike; line 1 relays the same way to output neuron 1 and carries
background traffic. Each condition sends `--pings` single events on line 0, `--gap` ms apart, and times each from the
write to the moment the host's output buffer holds its spike (polled every 50 us):

    depth 1 vs 4 layers   the chip's own processing grows with the number of layers; the interface's delay does not:
                          the difference is the chip's share per extra layer
    idle vs loaded        loaded: line 1 sends `--load` events every 0.5 ms throughout, so output traffic flows; if the
                          delay falls under load, the interface is batching events (flushed when a buffer fills or a
                          timer runs out)

    python chip/roundtrip.py --out results/roundtrip.json [--pings 300] [--gap 20] [--load 20]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snndec import chip  # noqa: E402


def relay(depth, width=2, weight=1.5):
    """depth layers of `width` neurons, neuron k of each layer driven only by neuron k below (one spike in, one out)."""
    import sinabs.activation as sa
    import sinabs.layers as sl
    mods = []
    for _ in range(depth):
        lin = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.eye(width) * weight)
        mods += [lin, sl.IAFSqueeze(batch_size=1, spike_threshold=1.0, min_v_mem=None, spike_fn=sa.SingleSpike,
                                    reset_fn=sa.MembraneReset())]
    return nn.Sequential(*mods)


def run(dev, pings, gap_s, load, timeout_s=0.5, poll_s=5e-5):
    spike = dev.samna.speck2f.event.Spike
    last = dev.cores[-1]
    ping = dev._events(torch.tensor([1.0, 0.0])[None, :, None, None], dev.cores[0])
    bg = dev._events(torch.tensor([0.0, 1.0])[None, :, None, None], dev.cores[0]) * load if load else []
    out, n_timeout, n_bg_out = [], 0, 0
    next_bg = time.perf_counter()
    for _ in range(pings):
        dev.output_sink.get_events()
        t0 = time.perf_counter()
        dev.input_source.write(ping)
        got = None
        while got is None:
            now = time.perf_counter()
            for e in dev.output_sink.get_events():
                if isinstance(e, spike) and e.layer == last:
                    if e.feature == 0 and got is None:
                        got = now
                    elif e.feature == 1:
                        n_bg_out += 1
            if bg and now >= next_bg:
                dev.input_source.write(bg)
                next_bg = now + 5e-4
            if now - t0 > timeout_s:
                n_timeout += 1
                break
            time.sleep(poll_s)
        if got is not None:
            out.append(1e3 * (got - t0))
        end = time.perf_counter() + gap_s                  # the gap, background still flowing when loaded
        while time.perf_counter() < end:
            if bg and time.perf_counter() >= next_bg:
                dev.input_source.write(bg)
                next_bg = time.perf_counter() + 5e-4
            time.sleep(poll_s)
    d = np.array(out)
    return {'pings': pings, 'received': int(len(d)), 'timeouts': n_timeout,
            'ms_p5_p25_p50_p75_p95': np.percentile(d, [5, 25, 50, 75, 95]).round(3).tolist() if len(d) else None,
            'ms_min': float(d.min()) if len(d) else None, 'background_outputs_seen': n_bg_out}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--pings', type=int, default=300)
    p.add_argument('--gap', type=float, default=20.0, help='ms between pings')
    p.add_argument('--load', type=int, default=20, help='background events per 0.5 ms when loaded')
    p.add_argument('--devkit', default='speck2fdevkit:0')
    a = p.parse_args()
    torch.set_num_threads(1)
    res = {'pings': a.pings, 'gap_ms': a.gap, 'load_events_per_0.5ms': a.load, 'conditions': {}}
    for depth in (1, 4):
        dev = chip.Devkit(relay(depth), 2, devkit=a.devkit, wait_time=0.0)
        dev.reset()
        for loaded in (False, True):
            key = f"depth{depth}_{'loaded' if loaded else 'idle'}"
            r = run(dev, a.pings, a.gap / 1e3, a.load if loaded else 0)
            r['cores'] = dev.cores
            res['conditions'][key] = r
            print(f"{key:16s}: {r['received']}/{r['pings']} returned; ms p5/25/50/75/95 {r['ms_p5_p25_p50_p75_p95']}"
                  f" (min {r['ms_min']})", flush=True)
            json.dump(res, open(a.out, 'w'), indent=1)
        dev.close()
    c = res['conditions']
    if all(c.get(k, {}).get('ms_p5_p25_p50_p75_p95') for k in ('depth1_idle', 'depth4_idle')):
        per = (c['depth4_idle']['ms_p5_p25_p50_p75_p95'][2] - c['depth1_idle']['ms_p5_p25_p50_p75_p95'][2]) / 3
        res['chip_ms_per_layer_from_medians'] = round(per, 4)
        print(f"chip's share: {per:.3f} ms per extra layer (median, idle); the rest of the round trip is the interface")
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
