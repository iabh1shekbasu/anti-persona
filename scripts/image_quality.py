"""Image quality of the released reactive protected images (docs/RESULTS.md §6): PSNR, SSIM, LPIPS-Alex and the largest
pixel change, each protected PNG against its clean test photo prepared exactly like the protection code reads it
(RGB -> 336 x 336 bicubic squash -> rounded; eval.yollava_victim.prepare_clean).

    python scripts/image_quality.py --pirbench <PIRBench folder> [--out quality.jsonl]

Needs scikit-image and lpips (pip install scikit-image lpips; LPIPS is skipped with a note if it is missing).
Expected (330 images, image seeds 0 and 202): PSNR 38.81 dB, SSIM 0.9453, LPIPS-Alex 0.0555, largest change 4/255.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.yollava_victim import prepare_clean  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pirbench', type=Path, required=True)
    p.add_argument('--out', type=Path, help='one JSON line per image')
    a = p.parse_args()
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    try:
        import lpips
        import torch
        net = lpips.LPIPS(net='alex', verbose=False)
    except ImportError as e:
        print(f'LPIPS skipped ({e})')
        net = None
    splits = json.loads((a.pirbench / 'splits.json').read_text())
    rows = []
    with tempfile.TemporaryDirectory() as tmp_name:  # holds the 336 x 336 clean renders; removed afterwards
        tmp = Path(tmp_name)
        for person in splits['identities']:
            for seed, items in sorted(person['protected']['reactive'].items()):
                for item in items:
                    clean = np.array(Image.open(prepare_clean(a.pirbench / item['photo'], tmp / 'c.png')).convert('RGB'))
                    prot = np.array(Image.open(a.pirbench / item['file']).convert('RGB'))
                    c, q = clean.astype(np.float64), prot.astype(np.float64)
                    row = dict(identity=person['internal_id'], seed=int(seed), file=item['file'],
                               max_change=float(np.abs(q - c).max()),
                               psnr=float(peak_signal_noise_ratio(clean, prot, data_range=255)),
                               ssim=float(structural_similarity(clean, prot, channel_axis=2, data_range=255)))
                    if net is not None:
                        t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() / 127.5 - 1  # noqa: E731
                        with torch.no_grad():
                            row['lpips'] = float(net(t(c), t(q)))
                    rows.append(row)
    if a.out:
        a.out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    finite = [r['psnr'] for r in rows if np.isfinite(r['psnr'])]
    print(f'{len(rows)} images; PSNR {np.mean(finite):.2f} dB (over {len(finite)} changed images), '
          f'SSIM {np.mean([r["ssim"] for r in rows]):.4f}, largest change {max(r["max_change"] for r in rows):.0f}/255'
          + (f', LPIPS-Alex {np.mean([r["lpips"] for r in rows]):.4f}' if net is not None else ''))


if __name__ == '__main__':
    main()
