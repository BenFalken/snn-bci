"""
Where does the Speck2f devkit's ~10 ms output delay come from? (2026-12-06)

The round-trip test (chip/roundtrip.py) found every output spike reaching the laptop 10 or 20 ms after its input,
whatever the network's depth or load: a fixed delivery cycle somewhere between the chip and Python. It also ran with
the board's stopwatch off, so every output spike's `timestamp` read 0 ("no timestamps"); samna's Speck2f Spike does
carry a timestamp once the devkit's stopwatch is enabled (motor/inference/speck.py enables it). This script tells the
candidates apart, on a relay network (one input event -> one output spike, 1 layer):

    baseline        as roundtrip.py: write one event, poll the output sink every 50 us, time to arrival
    blocking        the same, read with the sink's get_events_blocking instead of polling (is it our polling?)
    stopwatch       stopwatch enabled: each output spike's chip-side timestamp beside its laptop arrival. If the chip
                    stamps spikes at the moment they are produced, then (arrival - stamp) is the delivery delay alone,
                    and the stamps' spacing follows the pings' (20 ms) while arrivals bunch on the 10 ms cycle
    fast_output     the chip's factory_config.fast_output switched on (an output-interface mode samna exposes,
                    undocumented in our version); does the cycle change?

Also recorded: samna and sinabs versions and the board's firmware versions (the delivery cycle may live in firmware).

    python chip/devkit_diag.py --out results/devkit_diag.json [--pings 200] [--gap 20]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snndec import chip  # noqa: E402
from chip.roundtrip import relay  # noqa: E402


def stats(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return {'n': int(len(x)), 'min': round(float(x.min()), 3), 'p5_p50_p95': np.percentile(x, [5, 50, 95]).round(3).tolist(),
            'max': round(float(x.max()), 3)}


def pings(dev, n, gap_s, mode, sw=None, timeout_s=0.5, poll_s=5e-5):
    """n single events; per ping: write time, arrival time (s, perf_counter) and the output spike's timestamp."""
    spike = dev.samna.speck2f.event.Spike
    last = dev.cores[-1]
    ping = dev._events(torch.tensor([1.0, 0.0])[None, :, None, None], dev.cores[0])
    rows, t_sw0 = [], None
    if sw is not None:
        sw.set_enable_value(True)
        sw.start(reset=True)
        t_sw0 = time.perf_counter()
    for _ in range(n):
        dev.output_sink.get_events()
        t0 = time.perf_counter()
        dev.input_source.write(ping)
        got, ts = None, None
        while got is None and time.perf_counter() - t0 < timeout_s:
            if mode == 'blocking':
                try:
                    evs = dev.output_sink.get_events_blocking(1)
                except TypeError:
                    evs = dev.output_sink.get_events_blocking()
            else:
                evs = dev.output_sink.get_events()
            now = time.perf_counter()
            for e in evs:
                if isinstance(e, spike) and e.layer == last and e.feature == 0 and got is None:
                    got, ts = now, float(getattr(e, 'timestamp', np.nan))
            if got is None and mode != 'blocking':
                time.sleep(poll_s)
        rows.append((t0, got, ts))
        end = time.perf_counter() + gap_s
        while time.perf_counter() < end:
            time.sleep(poll_s)
    lat = [1e3 * (g - t) if g else None for t, g, _ in rows]
    out = {'mode': mode, 'pings': n, 'received': sum(g is not None for _, g, _ in rows), 'latency_ms': stats(lat)}
    out['latency_ms_hist_1ms'] = np.histogram([v for v in lat if v is not None], bins=np.arange(0, 41, 1))[0].tolist()
    stamps = np.array([s for _, g, s in rows if g is not None], float)
    out['timestamps_nonzero'] = bool(len(stamps) and np.nanmax(stamps) > 0)
    if sw is not None and out['timestamps_nonzero']:
        ok = [(t, g, s) for t, g, s in rows if g is not None and np.isfinite(s)]
        t = np.array([r[0] for r in ok]) - t_sw0
        g = np.array([r[1] for r in ok]) - t_sw0
        s = np.array([r[2] for r in ok])
        # the stopwatch's unit: fit stamps to write times (expect 1e-6 s per tick if microseconds)
        unit = float(np.polyfit(t, s, 1)[0]) if len(ok) > 2 else np.nan
        s_s = s / unit if np.isfinite(unit) and unit > 0 else s * 1e-6
        out['stopwatch_ticks_per_s'] = round(unit, 1)
        out['stamp_minus_write_ms'] = stats(1e3 * (s_s - t))       # chip-side time, plus the write path's offset
        out['arrival_minus_stamp_ms'] = stats(1e3 * (g - s_s))     # delivery: chip to Python
        out['stamp_spacing_ms'] = stats(1e3 * np.diff(s_s))
        out['write_spacing_ms'] = stats(1e3 * np.diff(t))
        out['arrival_spacing_ms'] = stats(1e3 * np.diff(g))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--pings', type=int, default=200)
    p.add_argument('--gap', type=float, default=20.0, help='ms between pings')
    p.add_argument('--devkit', default='speck2fdevkit:0')
    a = p.parse_args()
    torch.set_num_threads(1)
    import samna
    import sinabs
    res = {'samna': samna.__version__, 'sinabs': sinabs.__version__, 'pings': a.pings, 'gap_ms': a.gap, 'conditions': {}}

    def save():
        json.dump(res, open(a.out, 'w'), indent=1)

    dev = chip.Devkit(relay(1), 2, devkit=a.devkit, wait_time=0.0)
    try:
        res['firmware_versions'] = str(dev.device.get_firmware_versions())
    except Exception as e:                                              # noqa: BLE001
        res['firmware_versions'] = f'unavailable: {e}'
    dev.reset()
    sw = dev.device.get_stop_watch()
    for key, mode, use_sw in (('baseline', 'poll', False), ('blocking', 'blocking', False),
                              ('stopwatch', 'poll', True)):
        try:
            r = pings(dev, a.pings, a.gap / 1e3, mode, sw if use_sw else None)
        except Exception as e:                                          # noqa: BLE001
            r = {'error': repr(e)}
        res['conditions'][key] = r
        print(f"{key:12s}: {json.dumps({k: v for k, v in r.items() if k != 'latency_ms_hist_1ms'})}", flush=True)
        save()
    # fast_output: the same relay with the chip's fast output mode on
    try:
        cfg = dev.network.make_config(device=a.devkit)
        cfg.dvs_layer.pass_sensor_events = False
        for core in dev.cores:
            cfg.cnn_layers[core].monitor_enable = core == dev.cores[-1]
        cfg.factory_config.fast_output = True
        dev.device.get_model().apply_configuration(cfg)
        time.sleep(0.5)
        dev.reset()
        r = pings(dev, a.pings, a.gap / 1e3, 'poll', sw)
    except Exception as e:                                              # noqa: BLE001
        r = {'error': repr(e)}
    res['conditions']['fast_output'] = r
    print(f"{'fast_output':12s}: {json.dumps({k: v for k, v in r.items() if k != 'latency_ms_hist_1ms'})}", flush=True)
    save()
    dev.close()


if __name__ == '__main__':
    main()
