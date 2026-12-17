"""
Mesures sur le test au fil des checkpoints (epochs 10 à 100), pour les trois pertes : appuie la slide des courbes de perte.

Usage (depuis la racine du repo, CPU) : python scripts/metrics_checkpoints.py [--out ~/DLA_projet/DLA_DATA/metrics_checkpoints.csv]
Lit les images déjà générées (<results>/<run>_epochs/<run>/test_<epoch>/images) ; aucun modèle n'est chargé.
Mêmes définitions que compute_metrics.py : Delta E (CIEDE2000) et SSIM sur la créature, L1 sur l'image entière (échelle [0, 1]).
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_metrics import MASK_THR, load  # noqa: E402
from skimage.color import deltaE_ciede2000, rgb2lab  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

RUNS = ["tuxemon_scratch_all_L1", "tuxemon_scratch_all_cGAN", "tuxemon_scratch_all"]


def one(f):
    x, r = load(f), load(Path(str(f).replace("_fake_B", "_real_B")))
    m = r.min(-1) < MASK_THR / 255
    s = structural_similarity(x, r, channel_axis=-1, data_range=1.0, full=True)[1]
    return deltaE_ciede2000(rgb2lab(x), rgb2lab(r))[m].mean(), s[m].mean(), np.abs(x - r).mean()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path.home() / "DLA_DATA/results")
    p.add_argument("--out", type=Path, default=Path.home() / "DLA_projet/DLA_DATA/metrics_checkpoints.csv")
    a = p.parse_args()
    with ProcessPoolExecutor() as ex, open(a.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "epoch", "n_images", "deltaE_mask", "ssim_mask", "l1"])
        for r in RUNS:
            for e in range(10, 101, 10):
                v = np.array(list(ex.map(one, sorted((a.results / f"{r}_epochs" / r / f"test_{e}" / "images").glob("*_fake_B.png")))))
                w.writerow([r, e, len(v)] + [round(float(x), 4) for x in v.mean(0)])
