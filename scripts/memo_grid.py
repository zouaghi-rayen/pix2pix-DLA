"""
Figure principale de la section « Our Contribution » du mémo : une ligne par sprite de TEST, une colonne par modèle.

Usage (depuis la racine du repo) : python scripts/memo_grid.py [--results DIR] [--out memo/figures/fig_contribution.png]
Images au dernier checkpoint (aucune sélection d'epoch sur le test). Seuls PIL et matplotlib sont nécessaires.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# rang LPIPS du modèle L1 + cGAN sur les 41 images de test : 4, 19, 22, 25, 41 (le pire)
SPRITES = ["viviteel", "vivicinder", "pearamanca", "vivitron", "sapsnap"]
COLS = [("Contour\n(input)", "tuxemon_scratch_all", "real_A"),
        ("Fine-tuned\n371 images", "tuxemon_ft_all", "fake_B"),
        ("Scratch\n100 images", "tuxemon_scratch_100", "fake_B"),
        ("Scratch\n371 images", "tuxemon_scratch_all", "fake_B"),
        ("Scratch 371\nL1 only", "tuxemon_scratch_all_L1", "fake_B"),
        ("Scratch 371\ncGAN only", "tuxemon_scratch_all_cGAN", "fake_B"),
        ("Real sprite\n(target)", "tuxemon_scratch_all", "real_B")]
EPOCH = {"tuxemon_scratch_100": "latest"}   # epoch 372 (dernier) ; 100 pour les autres

p = argparse.ArgumentParser()
p.add_argument("--results", type=Path, default=Path.home() / "DLA_DATA/results")
p.add_argument("--dataset", type=Path, default=Path("datasets/tuxemon"))
p.add_argument("--out", type=Path, default=Path("memo/figures/fig_contribution.png"))
a = p.parse_args()

plt.rcParams["font.family"] = "DejaVu Sans"
fig, axes = plt.subplots(len(SPRITES), len(COLS), figsize=(7, 7 * len(SPRITES) / len(COLS)))
for i, s in enumerate(SPRITES):
    n = f"{s}-sheet"
    assert (a.dataset / "test" / f"{n}.png").exists() and not (a.dataset / "train" / f"{n}.png").exists(), n
    for j, (title, run, kind) in enumerate(COLS):
        f = a.results / f"{run}_epochs" / run / f"test_{EPOCH.get(run, 100)}" / "images" / f"{n}_{kind}.png"
        ax = axes[i, j]
        ax.imshow(Image.open(f).convert("RGB"), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c9ccd0"); sp.set_linewidth(0.6)
        if i == 0:
            ax.set_title(title, fontsize=8.5, pad=4)
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.04, hspace=0.04)
fig.savefig(a.out, dpi=300, bbox_inches="tight", pad_inches=0.03)
print(a.out)
