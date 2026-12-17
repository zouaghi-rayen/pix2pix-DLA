"""
Diversité à l'inférence : pour un même contour, les sorties changent-elles quand seul le dropout change ?

Pix2pix n'a pas d'entrée de bruit : le papier (Sec. 3.1) n'utilise que le dropout, actif aussi au test.
Chaque contour de test passe N fois dans G, une graine de dropout par passage (les mêmes pour tous les
modèles). G reste en mode train comme dans test.py (dropout actif, batchnorm sur l'image).

Mesures par image, sur les N sorties :
  div_lpips   LPIPS moyen entre deux sorties (toutes les paires)        -> diversité perçue
  div_deltaE  CIEDE2000 moyen entre deux sorties, pixels du monstre     -> diversité de couleur
  err_lpips, err_deltaE    distance moyenne au vrai sprite (mêmes métriques que compute_metrics.py)
  best_lpips, best_deltaE  distance au vrai sprite de la meilleure des N sorties (choisie avec la vérité)
Si la diversité est très inférieure à l'erreur, le dropout ne propose pas de vraies alternatives de couleur.
Contrôles : même graine -> sorties identiques ; dropout coupé -> diversité nulle.

Usage (depuis la racine du repo, CPU suffisant) :
  python scripts/inference_diversity.py --data_root ~/DLA_DATA --out ~/DLA_projet/DLA_DATA/diversite
  python scripts/inference_diversity.py --data_root ~/DLA_DATA --out /tmp/essai --max_images 2 --n 3   # essai
  --figures_only : refait les figures sans recalculer.
Sorties : diversite.csv, sorties.npz, resume.txt, fig8_diversite.png, fig9_diversite_exemples.png
"""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from skimage.color import deltaE_ciede2000, rgb2lab

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_metrics import MASK_THR, get_lpips, load  # noqa: E402
from interpret_gradcam import LABEL, Probe  # noqa: E402

RUNS = ["tuxemon_scratch_all_L1", "tuxemon_scratch_all", "tuxemon_scratch_all_cGAN"]
COLS = ["div_lpips", "div_deltaE", "err_lpips", "err_deltaE", "best_lpips", "best_deltaE"]


def tensor(x):
    return torch.from_numpy(x).permute(2, 0, 1)[None].float() * 2 - 1


@torch.no_grad()
def sample(g, a, seed):
    """Une sortie de G, arrondie sur 8 bits comme les images enregistrées par test.py."""
    torch.manual_seed(seed)
    y = (g.G(a.to(next(g.G.parameters()).device)) + 1) / 2
    return (y[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)


@torch.no_grad()
def lpips_batch(x, y):
    return get_lpips()(torch.cat([tensor(i) for i in x]), torch.cat([tensor(i) for i in y])).flatten().numpy()


def measure(ys, real):
    ys = [y / 255.0 for y in ys]
    m = real.min(-1) < MASK_THR / 255
    labs, lab_r = [rgb2lab(y)[m] for y in ys], rgb2lab(real)[m]
    pairs = list(itertools.combinations(range(len(ys)), 2))
    div_l = lpips_batch([ys[i] for i, _ in pairs], [ys[j] for _, j in pairs]).mean()
    div_e = np.mean([deltaE_ciede2000(labs[i], labs[j]).mean() for i, j in pairs])
    err_l = lpips_batch(ys, [real] * len(ys))
    err_e = np.array([deltaE_ciede2000(x, lab_r).mean() for x in labs])
    return dict(zip(COLS, map(float, (div_l, div_e, err_l.mean(), err_e.mean(), err_l.min(), err_e.min()))))


def controls(g, a):
    """Même graine -> identique ; dropout coupé -> identique quelle que soit la graine."""
    same = np.abs(sample(g, a, 0).astype(int) - sample(g, a, 0)).max()
    drops = [m for m in g.G.modules() if isinstance(m, torch.nn.Dropout)]
    for m in drops:
        m.eval()
    off = np.abs(sample(g, a, 0).astype(int) - sample(g, a, 1)).max()
    for m in drops:
        m.train()
    return int(same), int(off), len(drops)


def ci95(x):
    b = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


def read(out):
    with open(out / "diversite.csv") as fh:
        rows = list(csv.DictReader(fh))
    runs = list(dict.fromkeys(r["run"] for r in rows))
    names = sorted({r["image"] for r in rows})
    val = {(r["run"], r["image"]): r for r in rows}
    return runs, names, lambda run, c: np.array([float(val[run, n][c]) for n in names])


def summary(out, n, ctl):
    runs, names, v = read(out)
    t = [f"Diversité à l'inférence : {len(names)} contours de test, {n} sorties par contour, dropout seul.",
         "Intervalles : bootstrap 95 % sur les images. Un seul modèle entraîné par configuration.", ""]
    for r, (same, off, k) in ctl.items():
        t.append(f"Contrôles {LABEL.get(r, r)} : même graine, écart max {same}/255 ; {k} dropouts coupés, écart max {off}/255")
    t += ["", f"{'modèle':12s}" + "".join(f"{c:>13s}" for c in COLS) + "   div/err LPIPS  div/err ΔE"]
    for r in runs:
        x = {c: v(r, c) for c in COLS}
        t.append(f"{LABEL.get(r, r):12s}" + "".join(f"{x[c].mean():13.4f}" for c in COLS)
                 + f"{x['div_lpips'].mean() / x['err_lpips'].mean():16.1%}{x['div_deltaE'].mean() / x['err_deltaE'].mean():12.1%}")
    t.append("")
    for r in runs:
        for c in COLS[:2]:
            lo, hi = ci95(v(r, c))
            t.append(f"{LABEL.get(r, r):12s} {c:11s} {v(r, c).mean():.4f} [{lo:.4f} ; {hi:.4f}]  max sur une image {v(r, c).max():.4f} ({names[v(r, c).argmax()]})")
    t += ["", "Différences appariées (Wilcoxon, p bruts ; variabilité entre images, pas entre entraînements) :"]
    for a, b in itertools.combinations(runs, 2):
        for c in COLS[:2]:
            d = v(a, c) - v(b, c)
            p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d) else float("nan")
            t.append(f"  {LABEL.get(a, a)} - {LABEL.get(b, b)} {c} : {d.mean():+.4f}, p = {p:.1e}, {int((d > 0).sum())}/{len(d)} images > 0")
    (out / "resume.txt").write_text("\n".join(t) + "\n", encoding="utf-8")
    print("\n".join(t))


def figures(out, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs, names, v = read(out)
    lab = [LABEL.get(r, r) for r in runs]

    # distance entre deux sorties, comparée à la distance au vrai sprite
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    for ax, k, t in zip(axes, ("lpips", "deltaE"), ("LPIPS", "ΔE couleur (monstre)")):
        for i, r in enumerate(runs):
            for c, col, mk in ((f"div_{k}", "#2a78d6", "o"), (f"err_{k}", "#52514e", "D")):
                x = v(r, c)
                lo, hi = ci95(x)
                ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
                ax.plot(x.mean(), i, mk, color=col, ms=8, mec="white", mew=1.2,
                        label={"d": "entre deux sorties (dropout)", "e": "entre une sortie et le vrai sprite"}[c[0]] if i == 0 else None)
                ax.annotate(f"{x.mean():.3f}" if k == "lpips" else f"{x.mean():.1f}", (x.mean(), i), (0, 8),
                            textcoords="offset points", ha="center", fontsize=9)
        ax.set_title(t, fontsize=10); ax.set_xlim(left=0); ax.margins(x=0.08)
        ax.set_yticks(range(len(runs)), lab); ax.set_ylim(len(runs) - 0.5, -0.6)
        ax.grid(axis="x", color="#e6e6e3"); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(); fig.savefig(out / "fig8_diversite.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    # exemples : monstres choisis par quantile de diversité (moyenne des modèles), pas à la main
    z = np.load(out / "sorties.npz")
    order = np.argsort(np.mean([v(r, "div_deltaE") for r in runs], axis=0))
    pick = [names[order[round(q * (len(names) - 1))]] for q in (0.5, 1.0)]
    k = min(4, z[f"{runs[0]}|{names[0]}"].shape[0])
    vmax = max(z[f"{r}|{n}"].astype(float).std(0).mean(-1).max() for r in runs for n in pick)
    fig, axes = plt.subplots(len(pick) * len(runs), k + 3, figsize=(1.45 * (k + 3), 1.22 * len(pick) * len(runs)), squeeze=False)
    for p, n in enumerate(pick):
        a, b = load(args.dataset / "A" / "test" / f"{n}.png"), load(args.dataset / "B" / "test" / f"{n}.png")
        for i, r in enumerate(runs):
            row, ys = axes[p * len(runs) + i], z[f"{r}|{n}"]
            std = ys.astype(float).std(0).mean(-1)
            for ax, im in zip(row, [a, b] + list(ys[:k])):
                ax.imshow(im, interpolation="nearest")
            h = row[-1].imshow(std, cmap="Blues", vmin=0, vmax=vmax)
            row[0].set_ylabel(lab[i], fontsize=9)
            if p == i == 0:
                for ax, t in zip(row, ["contour", "vrai sprite"] + [f"sortie {j + 1}" for j in range(k)] + ["écart-type"]):
                    ax.set_title(t, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c3c2b7")
    fig.tight_layout(pad=0.3)
    cb = fig.colorbar(h, ax=axes, shrink=0.35, pad=0.015, aspect=25)
    cb.set_label("écart-type entre sorties (sur 255)", fontsize=8); cb.ax.tick_params(labelsize=8)
    fig.savefig(out / "fig9_diversite_exemples.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("Exemples (diversité médiane, puis maximale) :", pick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=Path, required=True, help="dossier contenant checkpoints/<run>/latest_net_G.pth")
    ap.add_argument("--dataset", type=Path, default=Path("datasets/tuxemon"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--n", type=int, default=10, help="sorties par contour")
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--figures_only", action="store_true")
    args = ap.parse_args()
    args.data_root, args.out = args.data_root.expanduser(), args.out.expanduser()
    if args.figures_only:
        return figures(args.out, args)
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = [p.stem for p in sorted((args.dataset / "A" / "test").glob("*.png"))][: args.max_images]
    rows, outs, ctl = [], {}, {}
    for r in args.runs:
        g = Probe(args.data_root / "checkpoints" / r / "latest_net_G.pth", device)
        for i, n in enumerate(names):
            a, b = load(args.dataset / "A" / "test" / f"{n}.png"), load(args.dataset / "B" / "test" / f"{n}.png")
            if i == 0:
                ctl[r] = controls(g, tensor(a))
            ys = [sample(g, tensor(a), s) for s in range(args.n)]
            outs[f"{r}|{n}"] = np.stack(ys)
            rows.append(dict(run=r, image=n, **measure(ys, b)))
            if i % 10 == 0:
                print(f"  {r} : {i + 1}/{len(names)}", flush=True)
    with open(args.out / "diversite.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "image"] + COLS)
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(args.out / "sorties.npz", **outs)
    summary(args.out, args.n, ctl)
    figures(args.out, args)


if __name__ == "__main__":
    main()
