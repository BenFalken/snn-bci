"""
Figure: why the chip network is calibrated, and the two calibrations.

  Why: the chip fires event by event. Monkey J, the final soft-reset Speck SNN of session 2009-09-16 (the network that
  ran on the devkit), one TYPICAL training reach: the session's training reach with the median peak hand speed (chosen
  on the movement alone; training data, which the evaluation never uses)
    a  every layer's spikes over the reach: the trained network (each step's input summed before any neuron fires),
       the chip uncalibrated (x1) and the chip with layer 1's threshold raised by the label-free factor (x1.5)
    b  the output layer's firing around peak hand speed, neuron by neuron
    c  what each decodes: the hand's velocity, the trained network, the uncalibrated chip through the trained readout,
       and the calibrated chip through the refitted linear readout that ran on the devkit
  The two calibrations, set once on training data
    d  input end: agreement of the chip model's output with the trained network's own output against the factor
       (calibration_panels.sweeps)
    e  output end: the real chip's accuracy as a share of software, trained readout and refitted
       (calibration_panels.panel_gains)

    python3 fig_calibration.py [--recompute]      -> figures/fig_calibration.{pdf,svg,png}
"""
from repo_paths import WORKSPACE  # noqa: E402
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import calibration_panels as cp
import style
from style import INK, MUTED

HERE = Path(__file__).parent
CACHE = HERE / "data" / "calibration_motor_time.json"
RED = "#c0392b"


SESSION = "sub-Jenkins_ses-20090916_behavior+ecephys"
SOFT = WORKSPACE / "motor_val_jenkins_soft"                 # the final soft-reset networks and their refitted readouts


def layer_events(network, events, k1):
    """snndec.chip.run_events with every layer's spikes kept (soft or hard reset, floor): a list of (T, n_l)."""
    import sinabs.activation as sa
    from snndec import chip
    seq = chip.quantized_layers(network)
    W = [m.weight.detach().numpy()[:, :, 0, 0] for m in seq if hasattr(m, "weight")]
    neurons = [m for m in seq if not hasattr(m, "weight")]
    scale = [k1] + [1.0] * (len(W) - 1)
    thr = [float(n.spike_threshold) * k for n, k in zip(neurons, scale)]
    floor = [float(n.min_v_mem) * k if n.min_v_mem is not None else -np.inf for n, k in zip(neurons, scale)]
    soft = [isinstance(getattr(n, "reset_fn", None), sa.MembraneSubtract) for n in neurons]
    v = [np.zeros(w.shape[0]) for w in W]
    out = [np.zeros((len(events), w.shape[0])) for w in W]
    for t, row in enumerate(events):
        incoming = chip.event_order(row)
        for li, w in enumerate(W):
            fired = []
            for i in incoming:
                v[li] += w[:, i]
                if soft[li]:
                    kk = np.floor(np.maximum(v[li], 0) / thr[li]).astype(int)
                    hot = np.flatnonzero(kk)
                    for h in hot:
                        fired.extend([h] * kk[h])
                    v[li][hot] -= kk[hot] * thr[li]
                else:
                    hot = np.flatnonzero(v[li] >= thr[li])
                    if len(hot):
                        fired.extend(hot.tolist())
                        v[li][hot] = 0.0
                np.maximum(v[li], floor[li], out=v[li])
            np.add.at(out[li][t], fired, 1)
            incoming = fired
    return out


def compute():
    """Every layer's spikes over one typical Jenkins training reach, three ways, and what each decodes."""
    import torch
    sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "chip"))
    from snndec import chip, data
    from snndec.convert import load
    from paths import MOTOR_DATA
    from motor_l1_sweep import decode
    from motor_chip import refit_decode
    torch.set_num_threads(4)
    scalers = str(HERE.parent / "motor" / "snn_training" / "velocity_scalers.json")
    k = next(float(l.split()[2]) for l in open(HERE.parent / "motor" / "speck_l1_factors_val_soft.txt")
             if l.startswith("jenkins_m1") and l.split()[1] == SESSION)
    model, _ = load(str(SOFT / "per_session_delay_soft_binarized_val" / SESSION / "best_model_weights.pth"))
    model.eval()
    sdir = str(Path(MOTOR_DATA) / "snn_datasets" / "hkm" / "jenkins_m1" / "mua" / SESSION)
    scale = data.velocity_scaler(sdir, scalers)
    trials = data.motor_split(sdir, "train", scalers)
    peak = [np.linalg.norm(data.unscale_velocity(t.y, *scale), axis=1).max() for t in trials]
    ti = int(np.argsort(peak)[len(peak) // 2])                       # the reach with the median peak speed
    t = trials[ti]
    readout = SOFT / "refit" / f"{SESSION}_readout.npz"
    with torch.no_grad():
        y_ref = model(torch.as_tensor(t.x)[None])[0].numpy()
        ev = chip.chip_events(model, model.input_events[0].numpy())
        full = {"trained": [s[0].numpy() for s in model.layer_spikes]}
        vel = {"truth": data.unscale_velocity(t.y, *scale)[:, 0].tolist(),
               "trained": data.unscale_velocity(y_ref, *scale)[:, 0].tolist()}
        for s in (1.0, k):
            net = chip.discretized(chip.linear_stack(model, s), model.host.n_out)
            cnt = layer_events(net, ev, s)
            assert np.array_equal(cnt[-1], chip.run_events(net, ev, (s,))), "layer_events differs from run_events"
            full[f"x{s:g}"] = cnt
        vel["x1"] = data.unscale_velocity(decode(model, full["x1"][-1]), *scale)[:, 0].tolist()      # trained readout
        vel[f"x{k:g}"] = refit_decode(full[f"x{k:g}"][-1], readout)[:, 0].tolist()                # refitted, mm/s
        vel[f"x{k:g}_trained_readout"] = data.unscale_velocity(decode(model, full[f"x{k:g}"][-1]), *scale)[:, 0].tolist()
    np.savez_compressed(CACHE.with_suffix(".npz"), **{f"{key}_L{i}": np.clip(c, 0, 255).astype(np.uint8)
                                                       for key, cs in full.items() for i, c in enumerate(cs)})
    return dict(session=SESSION, reach=ti, reaches=len(trials), peak_speed=float(peak[ti]), factor=k,
                widths=list(model.widths), velocity=vel, input_events_per_step=float(ev.sum() / len(ev)))


def smooth(x, n=10):                                   # 40 ms box (10 steps of 4 ms), for display only
    return np.convolve(np.asarray(x), np.ones(n) / n, mode="same")


def tint(color):
    """White to `color`: the shading of one condition's rasters."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("t", ["#ffffff", color])


def main():
    if CACHE.is_file() and CACHE.with_suffix(".npz").is_file() and "--recompute" not in sys.argv:
        R = json.load(open(CACHE))
    else:
        R = compute()
        json.dump(R, open(CACHE, "w"))
    Z = np.load(CACHE.with_suffix(".npz"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from snndec import data
    k = R["factor"]
    kk = f"x{k:g}"
    KEYS = ("trained", "x1", kk)
    LAB = {"trained": "as trained", "x1": "chip, ×1", kk: f"chip, ×{k:g}"}
    LONG = {"trained": "as trained (each step's input summed first)",
            "x1": "chip, uncalibrated: trained readout", kk: f"chip, layer 1 ×{k:g}: refitted readout"}
    COL = {"trained": style.MUTED, "x1": RED, kk: cp.STEP2}          # green: not the Jenkins orange of d-e

    style.apply()
    plt.rcParams["font.sans-serif"] = ["Arial", "Arial Unicode MS", "DejaVu Sans"]   # the arrow glyph in f
    W, H = 183.0, 178.0
    fig = plt.figure(figsize=(W * style.MM, H * style.MM))
    A = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def band(y, text, color):
        fig.text(3 / W, 1 - y / H, text, fontsize=6.6, color="white", fontweight="bold", va="top",
                 bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.3", fc=color, ec="none"))

    band(2, f"WHY · the chip fires event by event: monkey J, {R['input_events_per_step']:.0f} input events per 4 ms "
            f"step, a typical training reach (the median peak speed of {R['reaches']})", RED)
    # the shared legend, overhead
    for i, key in enumerate(KEYS):
        x = 8 + i * 62
        fig.add_artist(plt.Line2D([x / W, (x + 5) / W], [1 - 10.5 / H] * 2, color=COL[key], lw=2.2))
        fig.text((x + 6.5) / W, 1 - 10.5 / H, LONG[key], fontsize=5.8, va="center", color=INK)

    v = np.array(R["velocity"]["truth"])
    tt = np.arange(len(v)) * 0.004
    p = int(np.argmax(np.abs(v)))
    win = (tt >= tt[p] - 0.5) & (tt <= tt[p] + 0.5)
    tw = tt[win] - tt[p]

    # a: the network, layer by layer: every neuron a row, its spikes per 4 ms step shaded
    names = [f"layer {i + 1}" for i in range(len(R["widths"]) - 1)] + ["output"]
    heights = [10, 13, 13, 7]                                         # mm per layer strip (output on top)
    top0, gap, colw = 17, 3.2, 52
    axa = {}
    for c, key in enumerate(KEYS):
        x0 = 22 + c * (colw + 6)
        y = top0
        for li in reversed(range(len(names))):                       # output at the top, layer 1 at the bottom
            ax = A(x0, y, colw, heights[li])
            X = Z[f"{key}_L{li}"][win].T.astype(float)
            if li < len(names) - 1:                                   # hidden layers: a spike or none
                X, vmax = (X > 0).astype(float), 1.0
            else:                                                     # output: its count, on this version's own range
                vmax = max(np.percentile(X, 99), 1e-9)
            ax.imshow(X, aspect="auto", cmap=tint(COL[key] if key != "trained" else "#3b3f47"), vmin=0, vmax=vmax,
                      interpolation="nearest", extent=[tw[0], tw[-1], X.shape[0], 0], rasterized=True)
            ax.axvline(0, color="#000000", lw=0.4, ls=":", alpha=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#b8bcc4"); sp.set_linewidth(0.5)
            if c == 0:
                ax.text(-0.04, 0.5, f"{names[li]}\n({R['widths'][li]})", transform=ax.transAxes, ha="right",
                        va="center", fontsize=5.6, color=INK)
            if li < len(names) - 1:                                   # activity flows up into the next layer
                ax.annotate("", xy=(0.5, 1.0 + 1.9 / heights[li] * 1.3), xytext=(0.5, 1.0), xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", color=COL[key], lw=0.9, mutation_scale=6))
            axa[(c, li)] = ax
            y += heights[li] + gap
        axa[(c, len(names) - 1)].set_title(LAB[key], loc="center", fontsize=7, color=COL[key], fontweight="bold",
                                           pad=2.5)
        bot = axa[(c, 0)]
        bot.set_xticks([-0.4, 0, 0.4]); bot.tick_params(labelsize=5.2, length=2)
        bot.set_xlabel("time from peak hand speed (s)", fontsize=5.8, labelpad=1)

    # b: the output layer around peak hand speed, neuron by neuron (mean spikes per 4 ms step over +-100 ms)
    near = (tt >= tt[p] - 0.1) & (tt <= tt[p] + 0.1)
    yb = 82
    for r, key in enumerate(KEYS):
        ax = A(20, yb + r * 12.5, 62, 9.5)
        g = Z[f"{key}_L{len(R['widths']) - 1}"][near].astype(float).mean(0)
        ax.bar(np.arange(len(g)), g, width=0.8, color=COL[key])
        ax.set_xlim(-0.8, len(g) - 0.2)
        ax.set_ylim(0, None)
        ax.tick_params(labelsize=5.2, length=2)
        ax.text(1.01, 0.5, LAB[key], transform=ax.transAxes, fontsize=5.8, color=COL[key], va="center")
        if r < len(KEYS) - 1:
            ax.set_xticklabels([])
        if r == 0:
            ax.set_title("The output layer at peak hand speed", loc="left", fontsize=7, pad=3)
        if r == 1:
            ax.set_ylabel("spikes per step", fontsize=5.8, labelpad=1)
    ax.set_xlabel(f"output neuron (of {len(g)})", fontsize=5.8, labelpad=1)
    axb0 = fig.axes[-3]

    # c: what each decodes
    c_ax = A(122, 82, 58, 34)
    c_ax.plot(tw, v[win], color=INK, lw=1.4, label="hand")
    for key in KEYS:
        c_ax.plot(tw, np.array(R["velocity"][key])[win], color=COL[key], lw=1.0, label=LAB[key])
    c_ax.axvline(0, color="#000000", lw=0.4, ls=":", alpha=0.6)
    c_ax.set_xlim(-0.5, 0.5)
    c_ax.set_xlabel("time from peak hand speed (s)", fontsize=6)
    c_ax.set_ylabel("velocity x (mm/s)", fontsize=6)
    c_ax.tick_params(labelsize=5.5)
    c_ax.set_title("What each one decodes", loc="left", fontsize=7)
    c_ax.legend(fontsize=5.5, frameon=False, loc="upper left")

    band(126, "THE TWO CALIBRATIONS · set once on training data; the chip's weights never change", cp.STEP1)
    d, f = A(18, 137, 62, 32), A(110, 137, 70, 32)       # the label-free sweep and the readout refit (no label panel)
    cp.panel_sweep(d, "agree")
    cp.panel_gains(f)
    d.set_title("Input end: threshold, no labels", loc="left")
    f.set_title("Output end: readout refit", loc="left")
    for ax, l, x, y in ((axa[(0, len(names) - 1)], "a", -0.36, 1.45), (axb0, "b", -0.25, 1.55),
                        (c_ax, "c", -0.24, 1.06), (d, "d", -0.26, 1.05), (f, "e", -0.08, 1.05)):
        ax.text(x, y, l, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    style.save(fig, HERE / "figures" / "fig_calibration")
    print(f"wrote figures/fig_calibration; monkey J {R['session']}, reach {R['reach']} of {R['reaches']} "
          f"(peak {R['peak_speed']:.0f} mm/s), x{k:g}, "
          f"{R['input_events_per_step']:.0f} events/step; decoded at peak: " +
          ", ".join(f"{LAB[kk_]} {R['velocity'][kk_][p]:.0f}" for kk_ in KEYS) + f" (hand {v[p]:.0f}) mm/s")


if __name__ == "__main__":
    main()
