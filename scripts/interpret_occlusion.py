"""
Occlusion : on cache un carré de l'entrée et on regarde ce qui change en sortie (aucun gradient).

G : le carré du contour devient blanc (= pas de trait). On mesure sur le monstre le changement de
    luminosité (|dL|) et de couleur (distance dans le plan ab), en CIELAB, selon la distance au carré.
D : deux façons de remplacer un carré, puis variation du score moyen (logit, > 0 = jugé vrai).
    "blanc"   : le carré devient blanc dans le contour ET dans l'image (occlusion classique) ;
    "echange" : le carré de l'image générée est remplacé par celui du vrai sprite, et inversement.
    Les cartes "blanc" sont comparées à Grad-CAM (corrélation de Spearman par image).

Contrôle "norm. figee" sur G : la BatchNorm (batch 1) calcule ses statistiques sur toute l'image, donc cacher
un carré modifie un peu tous les pixels. On refait la mesure avec les statistiques de l'image non masquée.

Contrôle "remplissage" sur G : un carré blanc de 32 px dans un monstre n'existe presque jamais dans les données
(G y invente des couleurs fluo). On refait la mesure avec le contour flouté et avec le contour d'un autre monstre.

Même protocole que interpret_gradcam.py (mode train comme test.py, seed fixée) dont ce script réutilise le code.

Usage (depuis la racine du repo) :
  python scripts/interpret_occlusion.py --data_root ~/DLA_DATA --out ~/DLA_projet/DLA_DATA/interpretabilite
  ajouter --figures_only pour refaire résumé et figures, --max_images 3 pour un essai rapide.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.stats import spearmanr, wilcoxon

import interpret_gradcam as ig

SIZE, STRIDE = 32, 16                       # carré de 32 px = 8 pixels du sprite d'origine (64x64)
STARTS = range(0, 256 - SIZE + 1, STRIDE)
BINS = [("sous le carré", -1, 0), ("1-16", 0, 16), ("17-32", 16, 32), ("33-64", 32, 64), ("65-128", 64, 128), ("> 128", 128, 999)]


def squares():
    return [(i, j) for i in STARTS for j in STARTS]


def paste(img, i, j, src=1.0):
    out = img.clone()
    s = (..., slice(i, i + SIZE), slice(j, j + SIZE))
    out[s] = src[s] if torch.is_tensor(src) else src
    return out


def pixel_map(values):
    """Un score par carré -> carte 256x256 : chaque pixel reçoit la moyenne des carrés qui le couvrent."""
    total, count = np.zeros((256, 256)), np.zeros((256, 256))
    for (i, j), v in zip(squares(), values):
        total[i:i + SIZE, j:j + SIZE] += v
        count[i:i + SIZE, j:j + SIZE] += 1
    return total / count


def square_means(m):
    return np.array([m[i:i + SIZE, j:j + SIZE].mean() for i, j in squares()])


class FrozenNorm:
    """Rejoue les BatchNorm de G avec les statistiques de l'image non masquée."""

    def __init__(self, g):
        self.bn = [m for m in g.G.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        self.stats, self.mode = {}, "libre"
        for m in self.bn:
            m.register_forward_hook(self.hook)

    def hook(self, m, inputs, o):
        x = inputs[0]
        if self.mode == "mesure":
            self.stats[m] = x.mean((0, 2, 3), keepdim=True), x.var((0, 2, 3), keepdim=True, unbiased=False)
        if self.mode == "figee":
            mu, var = self.stats[m]
            return (x - mu) / (var + m.eps).sqrt() * m.weight.view(1, -1, 1, 1) + m.bias.view(1, -1, 1, 1)


DIST = {}


def distance(i, j):
    if (i, j) not in DIST:
        free = np.ones((256, 256))
        free[i:i + SIZE, j:j + SIZE] = 0
        DIST[i, j] = torch.from_numpy(distance_transform_edt(free))
    return DIST[i, j]


def occlude_G(g, norm, x, y, mode, src=1.0):
    """Renvoie (effet par carré sur le reste du monstre, profil par distance), pour dL puis dab."""
    m = ig.monster(y)[0, 0].cpu()
    norm.mode = "mesure"
    base = ig.lab_t(g(x))
    norm.mode = mode
    effect = np.zeros((2, len(squares())))
    prof = [[[] for _ in BINS] for _ in range(2)]
    for k, (i, j) in enumerate(squares()):
        if (paste(x, i, j) - x).abs().mean() < 0.01:     # pas de trait ici : rien à cacher
            continue
        d = (ig.lab_t(g(paste(x, i, j, src))) - base).cpu()
        dist = distance(i, j)
        for q, v in enumerate((d[0, 0].abs(), d[0, 1:].norm(dim=0))):
            out = m & (dist > 0)
            effect[q, k] = v[out].mean() if out.any() else 0
            for b, (_, lo, hi) in enumerate(BINS):
                sel = m & (dist > lo) & (dist <= hi)
                if sel.sum() >= 64:
                    prof[q][b].append(v[sel].mean().item())
    norm.mode = "libre"
    return effect, [[np.mean(p) if p else np.nan for p in q] for q in prof]


def occlude_D(D, x, img, other):
    """Variation du score moyen de D par carré : remplacement par du blanc, puis par l'autre image."""
    score = lambda a, b: D(ig.pair(a, b)).mean().item()
    s0, white, swap = score(x, img), [], []
    for i, j in squares():
        a, b, c = paste(x, i, j), paste(img, i, j), paste(img, i, j, other)
        white.append(0.0 if torch.equal(a, x) and torch.equal(b, img) else score(a, b) - s0)
        swap.append(0.0 if torch.equal(c, img) else score(x, c) - s0)
    return s0, np.array(white), np.array(swap)


def blur(x):
    return torch.from_numpy(gaussian_filter(x.cpu().numpy(), (0, 0, 12, 12))).to(x)


def control_fill(args, names, X, Y):
    """Premier modèle seulement : même profil par distance, avec trois remplissages du carré."""
    g = ig.Probe(args.data_root / "checkpoints" / args.runs[0] / "latest_net_G.pth", args.device)
    norm, rows = FrozenNorm(g), []
    print(f"{args.runs[0]} : contrôle du remplissage", flush=True)
    with torch.no_grad():
        for k, (n, x, y) in enumerate(zip(names, X, Y)):
            for fill, src in (("blanc", 1.0), ("flou", blur(x)), ("autre contour", X[(k + 1) % len(X)])):
                prof = occlude_G(g, norm, x, y, "figee", src)[1]
                rows += [dict(image=n, remplissage=fill, distance=b[0], dL=prof[0][q], dab=prof[1][q]) for q, b in enumerate(BINS)]
    write(args.out / "occlusion_G_remplissage.csv", rows)


def write(path, rows):
    if not rows:
        return                              # ex. --runs ..._L1 seul : pas de mesure sur D
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyse(args, names, X, Y):
    ckpt, prof_rows, d_rows, maps = args.data_root / "checkpoints", [], [], {}
    for run in args.runs:
        print(f"{run} : G", flush=True)
        g = ig.Probe(ckpt / run / "latest_net_G.pth", args.device)
        norm, fakes = FrozenNorm(g), []
        with torch.no_grad():
            for n, x, y in zip(names, X, Y):
                fakes.append((g(x).clamp(0, 1) * 255).round() / 255)
                for mode in ("libre", "figee"):
                    eff, prof = occlude_G(g, norm, x, y, mode)
                    if mode == "libre":
                        maps[f"{run}|{n}|G"] = eff
                    for b, (lab, _, _) in enumerate(BINS):
                        prof_rows.append(dict(run=run, image=n, normalisation=mode, distance=lab, dL=prof[0][b], dab=prof[1][b]))
        if run.endswith("_L1"):
            continue                        # D n'a pas influencé G dans ce run
        print(f"{run} : D", flush=True)
        D = ig.load_D(ckpt / run / "latest_net_D.pth", args.device)
        for n, x, y, f in zip(names, X, Y, fakes):
            touch = square_means(ig.monster(y)[0, 0].float().cpu().numpy()) > 0.05
            for kind, img, other, sign in (("genere", f, y, -1), ("vrai", y, f, 1)):
                with torch.no_grad():
                    s0, white, swap = occlude_D(D, x, img, other)
                cam = F.interpolate(ig.cam_D(D, x, img, sign)[2]["gradcam"], size=256, mode="bilinear", align_corners=False)
                cam = square_means(cam[0, 0].cpu().numpy())
                maps[f"{run}|{n}|D {kind} blanc"], maps[f"{run}|{n}|D {kind} echange"] = white, swap
                # cacher une zone qui pousse vers "faux" (sign=-1) doit faire monter le score, donc -sign * variation
                rho = spearmanr(cam[touch], -sign * white[touch])[0]
                d_rows.append(dict(run=run, image=n, entree=kind, score=s0, blanc_moyen=white[touch].mean(),
                                   blanc_hausse_max=white.max(), blanc_baisse_max=white.min(), echange_moyen=swap[touch].mean(),
                                   echange_hausse_max=swap.max(), echange_baisse_max=swap.min(), spearman_gradcam=rho))
    for name, rows in (("occlusion_G", prof_rows), ("occlusion_D", d_rows)):
        write(args.out / f"{name}.csv", rows)
    np.savez_compressed(args.out / "occlusion_cartes.npz", **maps)


# ------------------------------------------------------------------ résumé
def p0(v):
    return wilcoxon(v).pvalue if np.any(v != 0) else 1.0


def summary(args):
    G, Dr = ig.read(args.out / "occlusion_G.csv"), ig.read(args.out / "occlusion_D.csv")
    out = [f"G : carré de {SIZE} px caché dans le contour, changement moyen sur le monstre (CIELAB) selon la distance (px)"]
    for run in args.runs:
        for mode in ("libre", "figee"):
            out.append(f"  {run}, normalisation {mode}")
            for lab, _, _ in BINS:
                a, b = (ig.col(G, k, run=run, normalisation=mode, distance=lab) for k in ("dL", "dab"))
                ok = ~np.isnan(a)
                out.append(f"    {lab:>14s}  luminosité {a[ok].mean():5.2f}  couleur {b[ok].mean():5.2f}  (n={ok.sum()})")
    C = ig.read(args.out / "occlusion_G_remplissage.csv")
    out.append(f"G, contrôle du remplissage ({args.runs[0]}, normalisation figée) ; part = changement / changement à 1-16 px")
    for fill in dict.fromkeys(r["remplissage"] for r in C):
        near = [np.nanmean(ig.col(C, k, remplissage=fill, distance="1-16")) for k in ("dL", "dab")]
        for lab, _, _ in BINS:
            a, b = (ig.col(C, k, remplissage=fill, distance=lab) for k in ("dL", "dab"))
            ok = ~np.isnan(a)
            out.append(f"    {fill:13s} {lab:>14s}  luminosité {a[ok].mean():5.2f} ({a[ok].mean() / near[0]:4.0%})  "
                       f"couleur {b[ok].mean():5.2f} ({b[ok].mean() / near[1]:4.0%})  p={ig.pval(a[ok], b[ok]):.1e}")
    out.append("D : variation du score quand on remplace un carré touchant le monstre (moyenne, p = Wilcoxon contre 0)")
    for run in dict.fromkeys(r["run"] for r in Dr):
        for kind in ("genere", "vrai"):
            c = lambda k: ig.col(Dr, k, run=run, entree=kind)
            out.append(f"  {run} {kind:6s} score {c('score').mean():6.2f} | blanc {c('blanc_moyen').mean():+.2f} (p={p0(c('blanc_moyen')):.1e}) | "
                       f"échange {c('echange_moyen').mean():+.2f} (p={p0(c('echange_moyen')):.1e}), hausse max {c('echange_hausse_max').mean():+.2f}, "
                       f"baisse max {c('echange_baisse_max').mean():+.2f} | Spearman avec Grad-CAM {c('spearman_gradcam').mean():+.2f} "
                       f"(p={p0(c('spearman_gradcam')):.1e})")
    (args.out / "resume_occlusion.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


# ------------------------------------------------------------------ figures
def heat(img, m):
    return ig.overlay(img, torch.from_numpy(np.maximum(m, 0)).float()[None, None])


def signed(img, m, vmax):
    """Variation du score de D : orange = cacher la zone fait baisser le score, bleu = le fait monter."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("s", ["#a63c06", ig.ORANGE, "#f7f7f5", ig.BLUE, "#0f3f86"])
    t = np.clip(m / vmax, -1, 1)
    grey = np.repeat(ig.to_np(img).mean(-1, keepdims=True), 3, -1) * 0.45 + 0.55
    a = np.clip(np.abs(t) * 1.3, 0, 0.9)[..., None]
    return np.clip(grey * (1 - a) + cmap(t / 2 + 0.5)[..., :3] * a, 0, 1)


def frame(img, i, j):
    """Cadre bleu autour du carré caché."""
    out, c = img.copy(), np.array([int(ig.BLUE[k:k + 2], 16) / 255 for k in (1, 3, 5)])
    a, b, e, f = max(i - 3, 0), i + SIZE + 3, max(j - 3, 0), j + SIZE + 3
    for s in ((slice(a, a + 3), slice(e, f)), (slice(b - 3, b), slice(e, f)), (slice(a, b), slice(e, e + 3)), (slice(a, b), slice(f - 3, f))):
        out[s] = c
    return out


def figures(args, names, X, Y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run, maps = args.runs[0], np.load(args.out / "occlusion_cartes.npz")
    g = ig.Probe(args.data_root / "checkpoints" / run / "latest_net_G.pth", args.device)
    D = ig.load_D(args.data_root / "checkpoints" / run / "latest_net_D.pth", args.device)

    def save(fig, name):
        fig.savefig(args.out / name, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("  ", args.out / name)

    PG, PD = {}, {}
    for n in args.show:
        x, y = X[names.index(n)], Y[names.index(n)]
        eff = maps[f"{run}|{n}|G"]
        i, j = squares()[int(eff[1].argmax())]
        z = paste(x, i, j)
        with torch.no_grad():
            fake, occ = g(x).clamp(0, 1), g(z).clamp(0, 1)
            d = (ig.lab_t(occ) - ig.lab_t(fake))[0, 1:].norm(dim=0).cpu().numpy()
            f8 = (fake * 255).round() / 255
        PG[n] = {"contour": ig.to_np((x + 1) / 2), "fake": ig.to_np(fake), "carte": heat(fake, pixel_map(eff[1])),
                 "cache": frame(ig.to_np((z + 1) / 2), i, j), "sortie": frame(ig.to_np(occ), i, j),
                 "diff": frame(heat(fake, np.minimum(d, 40)), i, j)}
        PD[n] = {"fake": ig.to_np(fake), "vrai": ig.to_np(y)}
        for kind, img in (("genere", f8), ("vrai", y)):
            for how in ("blanc", "echange"):
                PD[n][f"{kind} {how}"] = signed(img, pixel_map(maps[f"{run}|{n}|D {kind} {how}"]), args.vmax)

    fig = plt.figure(figsize=(11, 5.6))
    ig.image_grid(fig, fig.add_gridspec(1, 1)[0], PG, [("contour", "contour"), ("fake", "généré"),
                  ("carte", "influence de\nchaque zone"), ("cache", "zone la plus\ninfluente cachée"),
                  ("sortie", "nouvelle\nsortie"), ("diff", "couleur\nmodifiée")], 11)
    save(fig, "occlusion_G.png")

    fig = plt.figure(figsize=(11, 5.6))
    ig.image_grid(fig, fig.add_gridspec(1, 1)[0], PD, [("fake", "image générée"), ("genere blanc", "zone cachée\n(blanc)"),
                  ("genere echange", "zone remplacée\npar la vraie"), ("vrai", "vrai sprite"),
                  ("vrai blanc", "zone cachée\n(blanc)"), ("vrai echange", "zone remplacée\npar la générée")], 11)
    cax = fig.add_axes([0.36, 0.04, 0.3, 0.018])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(-args.vmax, args.vmax),
                      matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#a63c06", ig.ORANGE, "#f7f7f5", ig.BLUE, "#0f3f86"])),
                      cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, colors=ig.MUTED, length=0)
    cb.set_label("variation du score de D (bleu : jugé plus vrai, orange : plus faux)", fontsize=10, color=ig.INK)
    save(fig, "occlusion_D.png")

    rows, fs = ig.read(args.out / "occlusion_G.csv"), 10
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for key, c, lab, mk in (("dL", ig.BLUE, "luminosité (trait, ombres)", "o"), ("dab", ig.ORANGE, "couleur", "s")):
        v = [ig.col(rows, key, run=run, normalisation="figee", distance=b[0]) for b in BINS[1:]]
        v = [x[~np.isnan(x)] for x in v]
        ax.errorbar(range(len(v)), [x.mean() for x in v], yerr=[ig.ci(x) for x in v], color=c, marker=mk, ms=6.5, lw=2, elinewidth=1, label=lab)
    ig.style(ax)
    ax.set_xticks(range(len(BINS) - 1), [b[0] for b in BINS[1:]], fontsize=fs)
    ax.set_ylim(0, None)
    ax.set_xlabel("distance au carré caché (px, image de 256)", fontsize=fs, color=ig.INK)
    ax.set_ylabel("changement (CIELAB)", fontsize=fs, color=ig.INK)
    ax.legend(fontsize=fs, frameon=False)
    save(fig, "occlusion_distance.png")


def setup():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=Path, required=True, help="dossier contenant checkpoints/ et results/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", default=ig.RUNS, help="le premier est celui des figures")
    ap.add_argument("--show", nargs="+", default=["vivicinder-sheet", "furnursus-sheet", "abesnaki-sheet"])
    ap.add_argument("--vmax", type=float, default=2, help="échelle des cartes de D (variation du logit)")
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--figures_only", action="store_true", help="réutilise les mesures déjà calculées")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.data_root, args.out = args.data_root.expanduser(), args.out.expanduser()
    args.out.mkdir(parents=True, exist_ok=True)
    src = next(iter(sorted(args.data_root.glob(f"results/*/{args.runs[0]}/test_*/images"))))
    names = [f.name[:-len("_real_A.png")] for f in sorted(src.glob("*_real_A.png"))]
    if args.max_images:
        names = list(dict.fromkeys([n for n in names if n in args.show] + names))[:max(args.max_images, len(args.show))]
    X = [ig.load(src / f"{n}_real_A.png").to(args.device) * 2 - 1 for n in names]
    Y = [ig.load(src / f"{n}_real_B.png").to(args.device) for n in names]
    print(f"{len(names)} images de test, {args.device}")
    return args, names, X, Y


def main():
    args, names, X, Y = setup()
    if not args.figures_only:
        analyse(args, names, X, Y)
        control_fill(args, names, X, Y)
    summary(args)
    figures(args, names, X, Y)


if __name__ == "__main__":
    main()
