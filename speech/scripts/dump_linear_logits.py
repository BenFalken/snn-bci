"""
Saves a CTC-trained linear decoder's (ann_controls.py: kalman_80ms, wiener_640ms) test logits in the layout
ngram_lm.py reads (keys 'session/i', (T, 41), blank last), so the speech linear decoders are scored with the same
phoneme 5-gram as every other speech decoder.

    python dump_linear_logits.py --run ~/Downloads/speech_linear/kalman_80ms_192ep --out kalman_logits.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import ann_controls as ac  # noqa: E402
from snnDecoder.dataset import SessionBatches, load_partitions  # noqa: E402
from snnDecoder.utils import edit_distance, greedy_decode  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='<out-dir>/<name> of an ann_controls.py run (.json and .pt)')
    p.add_argument('--data-dir', default=None, help="default: the run's own")
    p.add_argument('--out', required=True)
    a = p.parse_args()
    meta = json.load(open(a.run + '.json'))
    args = meta['args']
    parts = load_partitions(a.data_dir or args['data_dir'], args['sessions'], 'test')
    ac.N_IN = int(parts[0].features[0].shape[1])
    model = ac.MODELS[args['model']](len(args['sessions']))
    model.load_state_dict(torch.load(a.run + '.pt', map_location='cpu'))
    model.eval()
    out, edit, phones = {}, 0, 0
    with torch.no_grad():
        for day, part in enumerate(parts):
            for i in range(len(part)):
                x = torch.as_tensor(np.asarray(part.features[i], np.float32))[None]
                lg = model(x, torch.tensor([day]))
                n = int(ac.out_lengths(model, torch.tensor([x.shape[1]]))[0])
                lg = lg[0, :n].numpy()
                out[f'{part.session}/{i}'] = lg.astype(np.float32)
                t = list(part.labels[i])
                edit += edit_distance(greedy_decode(lg, ac.BLANK), t)
                phones += len(t)
    np.savez_compressed(a.out, **out)
    print(f"{meta['model']}: {len(out)} sentences, greedy PER {edit / phones:.4f} "
          f"(training's best {min(meta['history']['test_per']):.4f}) -> {a.out}")


if __name__ == '__main__':
    main()
