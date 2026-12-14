"""
Contrôles d'un dataset pix2pix produit par prepare_tuxemon.py.

Usage : python scripts/check_dataset.py datasets/tuxemon
Code de sortie 1 si un contrôle bloquant échoue (taille/mode, A/B incohérents, fuite train/test).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1])
ok = True
names = {}
ratios, empty, dark = [], [], []

for split in ("train", "test"):
    files = sorted((root / split).glob("*.png"))
    names[split] = {f.name for f in files}
    print(f"[{split}] {len(files)} images AB")
    bad = []
    for f in files:
        im = Image.open(f)
        if im.size != (512, 256) or im.mode != "RGB":
            bad.append(f"{f.name} {im.size} {im.mode}")
            continue
        a = np.asarray(im.convert("L"))[:, :256]
        m = a.mean()
        if m > 253:
            empty.append(f"{split}/{f.name} ({m:.1f})")
        elif m < 100:
            dark.append(f"{split}/{f.name} ({m:.1f})")
        ratios.append((a < 128).mean())               # proportion de pixels de trait
    if bad:
        ok = False
        print(f"  ECHEC {len(bad)} images pas en 512x256 RGB : {bad[:10]}")
    else:
        print("  OK toutes en 512x256 RGB")

    na = {f.name for f in (root / "A" / split).glob("*.png")}
    nb = {f.name for f in (root / "B" / split).glob("*.png")}
    if na == nb == names[split]:
        print("  OK A/, B/ et AB ont les mêmes noms")
    else:
        ok = False
        print(f"  ECHEC noms différents : A^B={sorted(na ^ nb)[:10]} AB^A={sorted(names[split] ^ na)[:10]}")

leak = names["train"] & names["test"]
print(f"{'ECHEC' if leak else 'OK'} monstres communs train/test : {len(leak)} {sorted(leak)[:10]}")
ok &= not leak

print(f"Contours quasi vides (moy. A > 253) : {len(empty)} {empty}")
print(f"Contours quasi noirs (moy. A < 100) : {len(dark)} {dark}")
r = np.array(ratios)
print(f"Proportion de pixels de trait dans A (< 128) : moyenne {r.mean():.4f}, écart-type {r.std():.4f}, "
      f"min {r.min():.4f}, max {r.max():.4f}")
sys.exit(0 if ok else 1)
