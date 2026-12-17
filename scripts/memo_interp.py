"""
Figure d'interprétabilité du mémo, en anglais (même calcul que scripts/interpret_gradcam.py, mêmes poids).

Usage (depuis la racine du repo, CPU suffisant) : python scripts/memo_interp.py [--data_root ~/DLA_DATA]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interpret_gradcam as ig  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data_root", type=Path, default=Path.home() / "DLA_DATA")
p.add_argument("--out", type=Path, default=Path("memo/figures/fig_interp.png"))
p.add_argument("--show", nargs="+", default=["vivicinder-sheet", "vivitron-sheet"])
a = p.parse_args()
a.device, run = "cpu", "tuxemon_scratch_all"

files = sorted((a.data_root / f"results/{run}_epochs/{run}/test_100/images").glob("*_real_A.png"))
names = [f.name[:-len("_real_A.png")] for f in files]
assert len(names) == 41
X = [ig.load(f) * 2 - 1 for f in files]
Y = [ig.load(str(f).replace("_real_A", "_real_B")) for f in files]
P = ig.panels(a, names, X, Y, run)

cols = [("contour", "Contour"), ("généré", "Generated"), ("32px", "Skip 32 px\nremoved"),
        ("<=16px", "Layers ≤ 16 px\nremoved"), ("D faux", "Grad-CAM of D\n(“fake”)")]
fig, axes = plt.subplots(len(P), len(cols), figsize=(3.5, 3.5 * len(P) / len(cols)))
for i, q in enumerate(P.values()):
    for j, (k, t) in enumerate(cols):
        ax = axes[i, j]
        ax.imshow(q[k], interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c9ccd0"); s.set_linewidth(0.5)
        if i == 0:
            ax.set_title(t, fontsize=6, pad=3)
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.04, hspace=0.04)
fig.savefig(a.out, dpi=400, bbox_inches="tight", pad_inches=0.02)
print(a.out)
