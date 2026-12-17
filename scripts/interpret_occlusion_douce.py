"""
Occlusion de G avec une gomme à bords doux (complète interpret_occlusion.py, dont les résultats sont conservés).

Pourquoi : un carré blanc à bords nets à l'intérieur d'un monstre n'existe pas dans les données ; G y invente des
couleurs fluo (bleu, vert) qui n'apprennent rien sur le modèle. Ici les traits s'estompent : effacement total dans
les 24 px centraux, puis retour progressif au contour d'origine jusqu'au bord d'un carré de 48 px.

Mesures sur le monstre, en CIELAB, avec la BatchNorm figée sur l'image complète (un effet à distance ne peut donc pas
venir des statistiques de l'image) :
  - changement selon la distance au bord de la zone effacée, pour la gomme douce et pour le carré blanc de même taille ;
  - chroma produite dans la zone effacée, pour vérifier que l'artefact fluo a disparu.

Usage (depuis la racine du repo, CPU suffisant) :
  python scripts/interpret_occlusion_douce.py --data_root ~/DLA_DATA --out ~/DLA_projet/DLA_DATA/interpretabilite
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

import interpret_gradcam as ig
from interpret_occlusion import FrozenNorm, write

SIZE, CORE, STRIDE = 48, 24, 16
BINS = [("dans la zone", -1, 0), ("1-16", 0, 16), ("17-32", 16, 32), ("33-64", 32, 64), ("65-128", 64, 128), ("> 128", 128, 999)]
RUN = "tuxemon_scratch_all"


def mask(i, j, kind="douce", size=SIZE, core=CORE):
    """1 = effacé, 0 = intact ; nul hors du carré size x size."""
    m = torch.zeros(1, 1, 256, 256)
    if kind == "nette":
        m[..., i:i + size, j:j + size] = 1
        return m
    edge = (size - core) / 2
    t = torch.arange(size) + 0.5
    r = (torch.minimum(t, size - t) / edge).clamp(max=1)
    r = (1 - torch.cos(np.pi * r)) / 2                     # montée douce, sans cassure
    m[..., i:i + size, j:j + size] = r[:, None] * r[None, :]
    return m


def erase(x, m):
    return x * (1 - m) + m                                 # +1 = blanc = pas de trait


def planche(g, norm, names, src, path):
    """Toutes les créatures de test : croquis, sortie, croquis gommé (haut de la créature, zone de 64 px), nouvelle sortie."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    per, rows = 3, -(-len(names) // 3)
    fig = plt.figure(figsize=(per * 4.5, rows * 1.18))
    outer = fig.add_gridspec(1, per, wspace=0.08, left=0.02, right=0.995, top=0.972, bottom=0.004)
    grids = [outer[c].subgridspec(rows, 4, wspace=0.04, hspace=0.06) for c in range(per)]
    for k, n in enumerate(names):
        x, y = ig.load(src / f"{n}_real_A.png") * 2 - 1, ig.load(src / f"{n}_real_B.png")
        m = ig.monster(y)[0, 0].numpy()
        i = int(np.clip(np.where(m.any(1))[0][0] + 4, 0, 192))
        j = int(np.clip(np.where(m[i:i + 48].any(0))[0].mean() - 32, 0, 192))
        z = erase(x, mask(i, j, "douce", 64, 36))
        with torch.no_grad():
            norm.mode = "mesure"; b = g(x)
            norm.mode = "figee"; o = g(z)
        for q, (im, t) in enumerate((((x + 1) / 2, "croquis"), (b, "sortie de G"), ((z + 1) / 2, "croquis gommé"), (o, "nouvelle sortie"))):
            ax = fig.add_subplot(grids[k % per][k // per, q])
            ax.imshow(ig.to_np(im), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#c9ccd0")
            if q == 2:
                ax.add_patch(Rectangle((j, i), 64, 64, fill=False, ec="#5b6169", lw=0.8, ls=(0, (3, 2))))
            if k < per:
                ax.set_title(t, fontsize=8)
            if q == 0:
                ax.set_ylabel(n.replace("-sheet", ""), fontsize=8)
    fig.savefig(path, dpi=200, facecolor="white"); plt.close(fig)
    print(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--planche", action="store_true", help="seulement occlusion_G_douce_toutes.png, sans refaire les mesures")
    a = ap.parse_args()
    src = next(iter(sorted(a.data_root.expanduser().glob(f"results/*/{RUN}/test_100/images"))))
    out = a.out.expanduser()
    names = [f.name[:-11] for f in sorted(src.glob("*_real_A.png"))][: a.max_images]
    g = ig.Probe(a.data_root.expanduser() / f"checkpoints/{RUN}/latest_net_G.pth", "cpu")
    norm, rows, worst = FrozenNorm(g), [], 0.0
    if a.planche:
        return planche(g, norm, names, src, out / "occlusion_G_douce_toutes.png")
    pos = [(i, j) for i in range(0, 257 - SIZE, STRIDE) for j in range(0, 257 - SIZE, STRIDE)]
    for k, n in enumerate(names):
        x, y = ig.load(src / f"{n}_real_A.png") * 2 - 1, ig.load(src / f"{n}_real_B.png")
        m = ig.monster(y)[0, 0].numpy()
        with torch.no_grad():
            norm.mode = "mesure"
            base = ig.lab_t(g(x))[0].numpy()
            norm.mode = "figee"
            worst = max(worst, np.abs(ig.lab_t(g(x))[0].numpy() - base).max())      # sans rien effacer : doit être ~0
            acc = {}
            for i, j in pos:
                if m[i:i + SIZE, j:j + SIZE].mean() < 0.5:      # la zone effacée doit être surtout dans le monstre
                    continue
                free = np.ones((256, 256)); free[i:i + SIZE, j:j + SIZE] = 0
                dist = distance_transform_edt(free)
                for kind in ("douce", "nette"):
                    o = ig.lab_t(g(erase(x, mask(i, j, kind))))[0].numpy()
                    dL, dab = np.abs(o[0] - base[0]), np.hypot(*(o[1:] - base[1:]))
                    ch = [np.hypot(*v[1:])[(dist == 0) & m].mean() for v in (base, o)]
                    for lab, lo, hi in BINS:
                        s = m & (dist > lo) & (dist <= hi)
                        if s.sum() >= 64:
                            acc.setdefault((kind, lab), []).append((dL[s].mean(), dab[s].mean(), *ch))
        for (kind, lab), v in acc.items():
            q = np.mean(v, 0)
            rows.append(dict(image=n, gomme=kind, distance=lab, zones=len(v), dL=q[0], dab=q[1], chroma_avant=q[2], chroma_apres=q[3]))
        print(f"{k + 1}/{len(names)} {n}", flush=True)
    write(out / "occlusion_G_douce.csv", rows)
    c = lambda k, kind, lab: np.array([r[k] for r in rows if r["gomme"] == kind and r["distance"] == lab])
    t = [f"G ({RUN}), zone de {SIZE} px effacée dans le contour, BatchNorm figée ; moyenne par image puis entre images (IC 95 %)",
         f"Contrôle : écart sans rien effacer {worst:.1e}"]
    for kind in ("douce", "nette"):
        u, v = c("chroma_avant", kind, "dans la zone"), c("chroma_apres", kind, "dans la zone")
        t.append(f"  gomme {kind} : chroma dans la zone {u.mean():.1f} avant, {v.mean():.1f} après (n={len(u)})")
        for lab, _, _ in BINS:
            p, q = c("dL", kind, lab), c("dab", kind, lab)
            if len(p) > 1:
                t.append(f"    {lab:>13s}  luminosité {p.mean():5.2f} ± {ig.ci(p):.2f}  couleur {q.mean():5.2f} ± {ig.ci(q):.2f}  (n={len(p)})")
    (out / "resume_occlusion_douce.txt").write_text("\n".join(t) + "\n")
    print("\n".join(t))


if __name__ == "__main__":
    main()
