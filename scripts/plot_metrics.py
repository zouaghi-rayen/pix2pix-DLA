"""
Graphiques à partir des sorties de compute_metrics.py (PNG 300 dpi dans <metrics>/plots/).

Usage : python scripts/plot_metrics.py            (ou --metrics metrics/_test_n5 pour un essai)
Meilleur checkpoint = LPIPS moyen minimal sur le test (colonne best_lpips) : optimiste, pas de validation.
Si des runs tuxemon_scratch_* existent, ils sont tracés avec les runs fine-tunés (tirets) et une grille
qualitative fine-tuning vs scratch est ajoutée ; les runs d'ablation (_L1, _cGAN) donnent grid_ablation.png.
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

METRICS = [  # (colonne, libellé, sens)
    ("l1", "L1 (image entière)", "↓"), ("l1_mask", "L1 (monstre)", "↓"),
    ("psnr", "PSNR (image entière, dB)", "↑"), ("psnr_mask", "PSNR (monstre, dB)", "↑"),
    ("ssim", "SSIM (image entière)", "↑"), ("ssim_mask", "SSIM (monstre)", "↑"),
    ("lpips", "LPIPS-Alex", "↓"), ("deltaE_mask", "ΔE CIEDE2000 (monstre)", "↓"),
    ("edge_f1", "F1 des contours (tolérance 2 px)", "↑"),
    ("sat_fake_mask", "Saturation moyenne (monstre)", "≈ vrais sprites"),
]
GRID_NAMES = ["abesnaki-sheet", "brachifor-sheet", "firomenis-sheet", "gryfix-sheet",
              "komodraw-sheet", "nebufin-sheet", "sapsnap-sheet", "velocitile-sheet"]
INIT_LABEL = {"pretrained": "fine-tuning", "scratch": "from scratch",
              "scratch_L1": "scratch, L1 seule", "scratch_cGAN": "scratch, cGAN seul"}
STYLE = {"pretrained": "-", "scratch": "--", "scratch_L1": ":", "scratch_cGAN": "-."}


def label(m, d):
    return f"{m} ({d} meilleur)" if d in "↓↑" else f"{m} ({d})"


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=300)
    plt.close(fig)
    print("  ", out / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, default=Path("metrics"))
    ap.add_argument("--results_root", type=Path, default=Path("results"))
    ap.add_argument("--checkpoints_dir", type=Path, default=Path("checkpoints"))
    ap.add_argument("--gt_dir", type=Path, default=Path("datasets/tuxemon/B/test"))
    args = ap.parse_args()
    out = args.metrics / "plots"
    out.mkdir(parents=True, exist_ok=True)

    summary = read_csv(args.metrics / "summary.csv")
    per_image = read_csv(args.metrics / "per_image.csv")
    f = lambda s, k: float(s[k]) if s.get(k) not in ("", None) else np.nan
    base = next((s for s in summary if s["run"] == "baseline"), None)
    runs = sorted({(s["init"], int(s["n_train"]), s["run"]) for s in summary if s["init"] in STYLE})
    inits = sorted({i for i, _, _ in runs})
    ns = sorted({n for _, n, _ in runs})
    color = {n: plt.cm.viridis(k / max(len(ns) - 1, 1) * 0.85) for k, n in enumerate(ns)}
    by_run = {r: sorted([s for s in summary if s["run"] == r], key=lambda s: int(s["epoch"])) for _, _, r in runs}
    best = {r: next(s for s in rows if s.get("best_lpips") == "1") for r, rows in by_run.items()}
    last = {r: rows[-1] for r, rows in by_run.items()}
    sat_real = np.nanmean([f(s, "sat_real_mask_mean") for s in summary if s["init"] in STYLE])

    # 1. métrique = f(epoch)
    for m, lab, d in METRICS:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for init, n, r in runs:
            rows = by_run[r]
            ax.plot([int(s["epoch"]) for s in rows], [f(s, f"{m}_mean") for s in rows], STYLE[init], marker="o",
                    ms=3, color=color[n], label=f"{INIT_LABEL[init]}, {n} images")
            ax.plot(int(best[r]["epoch"]), f(best[r], f"{m}_mean"), "*", ms=12, color=color[n], mec="k")
        if base:
            ax.axhline(f(base, f"{m}_mean"), ls=":", color="gray", label="baseline edges2shoes")
        if m == "sat_fake_mask":
            ax.axhline(sat_real, ls=":", color="k", label="vrais sprites")
        ax.set(xlabel="epoch", ylabel=lab, title=f"{label(lab, d)} selon l'epoch (★ = meilleur LPIPS)")
        ax.legend(fontsize=7)
        save(fig, out, f"epoch_{m}.png")

    # 2. métrique = f(n_train), meilleur et dernier checkpoint
    for m, lab, d in METRICS:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for ax, (title, pick) in zip(axes, [("meilleur checkpoint (LPIPS test)", best), ("dernier checkpoint", last)]):
            for init in inits:
                pts = sorted((n, pick[r]) for i, n, r in runs if i == init)
                ax.errorbar([n for n, _ in pts], [f(s, f"{m}_mean") for _, s in pts],
                            yerr=[f(s, f"{m}_std") for _, s in pts], fmt=STYLE[init] + "o", capsize=3,
                            label=INIT_LABEL[init])
            if base:
                ax.axhline(f(base, f"{m}_mean"), ls=":", color="gray", label="baseline edges2shoes")
            if m == "sat_fake_mask":
                ax.axhline(sat_real, ls=":", color="k", label="vrais sprites")
            ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.minorticks_off()
            ax.set(xlabel="nombre d'images d'entraînement (log)", title=title)
            ax.legend(fontsize=7)
        axes[0].set_ylabel(lab)
        fig.suptitle(f"{label(lab, d)} selon la taille du jeu d'entraînement (moyenne ± écart-type)")
        save(fig, out, f"ntrain_{m}.png")

    # 3. intersection d'histogrammes Lab (a, b) = f(epoch)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, c in zip(axes, "ab"):
        for init, n, r in runs:
            rows = by_run[r]
            ax.plot([int(s["epoch"]) for s in rows], [f(s, f"lab_inter_{c}") for s in rows], STYLE[init],
                    marker="o", ms=3, color=color[n], label=f"{INIT_LABEL[init]}, {n} images")
        if base:
            ax.axhline(f(base, f"lab_inter_{c}"), ls=":", color="gray", label="baseline edges2shoes")
        ax.set(xlabel="epoch", title=f"canal {c} (↑ meilleur)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("intersection d'histogrammes")
    fig.suptitle("Intersection des histogrammes Lab (teinte) sur le test set, monstre seulement")
    save(fig, out, "epoch_lab_inter_ab.png")

    # 4. boxplots LPIPS et ΔE par run (meilleur checkpoint)
    for m, lab, d in [("lpips", "LPIPS-Alex", "↓"), ("deltaE_mask", "ΔE CIEDE2000 (monstre)", "↓")]:
        groups = [("baseline", "0")] if base else []
        groups += [(r, best[r]["epoch"]) for _, _, r in runs]
        data = [[float(p[m]) for p in per_image if p["run"] == r and p["epoch"] == e] for r, e in groups]
        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(groups)), 4.5))
        ax.boxplot(data)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([r.replace("tuxemon_", "") for r, _ in groups], rotation=30)
        ax.set(ylabel=lab, title=f"{label(lab, d)} par image, meilleur checkpoint de chaque run")
        save(fig, out, f"box_{m}.png")

    # 5. pertes d'entraînement lissées
    pat = re.compile(r"epoch: (\d+), iters: (\d+).*G_GAN: ([\d.]+), G_L1: ([\d.]+), D_real: ([\d.]+), D_fake: ([\d.]+)")
    for init in inits:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
        for _, n, r in [x for x in runs if x[0] == init]:
            log = args.checkpoints_dir / r / "loss_log.txt"
            if not log.exists():
                continue
            v = np.array([[float(x) for x in m.groups()] for m in map(pat.search, log.read_text().splitlines()) if m])
            it = (v[:, 0] - 1) * n + v[:, 1]
            k = max(len(v) // 30, 1)  # moyenne glissante sur ~3 % du run
            for ax, j, name in zip(axes.flat, range(2, 6), ["G_GAN", "G_L1", "D_real", "D_fake"]):
                ax.plot(it[k - 1:], np.convolve(v[:, j], np.ones(k) / k, "valid"), color=color[n], label=f"{n} images")
                ax.set_title(name)
        for ax in axes.flat:
            ax.axvline(ax.get_xlim()[1] / 2, ls=":", color="gray")  # début de la décroissance du lr
            ax.legend(fontsize=7)
        for ax in axes[1]:
            ax.set_xlabel("itération (pointillé : début de la décroissance du learning rate)")
        fig.suptitle(f"Pertes d'entraînement lissées ({INIT_LABEL[init]})")
        save(fig, out, f"losses_{init}.png")

    # 6. grilles qualitatives (meilleur checkpoint de chaque run)
    def fake_path(r):
        d = next(args.results_root.glob(f"*/{r}"))
        e = best[r]["epoch"]
        return (d / f"test_{e}" if (d / f"test_{e}").exists() else d / "test_latest") / "images"

    a_dir = args.gt_dir.parents[1] / "A" / args.gt_dir.name
    def grid(cols, name, title):
        fig, axes = plt.subplots(len(GRID_NAMES), len(cols), figsize=(1.6 * len(cols), 1.6 * len(GRID_NAMES)))
        for i, g in enumerate(GRID_NAMES):
            for j, (t, p) in enumerate(cols):
                ax = axes[i, j]
                ax.imshow(Image.open(p(g)).convert("RGB"), interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(t, fontsize=8)
        fig.suptitle(title, fontsize=10)
        save(fig, out, name)

    edge = ("contour", lambda g: a_dir / f"{g}.png")
    real = ("vrai", lambda g: args.gt_dir / f"{g}.png")
    ft = [(n, r) for i, n, r in runs if i == "pretrained"]
    cols = [edge]
    if base:
        cols.append(("baseline", lambda g: args.results_root / f"baseline/edges2shoes_pretrained/test_latest/images/{g}_fake.png"))
    cols += [(f"ft {n}", lambda g, r=r: fake_path(r) / f"{g}_fake_B.png") for n, r in ft] + [real]
    grid(cols, "grid_finetuning.png", "Fine-tuning : meilleur checkpoint (LPIPS test) selon le nombre d'images")
    sc = {n: r for i, n, r in runs if i == "scratch"}
    if sc:
        cols = [edge]
        for n, r in ft:
            cols.append((f"ft {n}", lambda g, r=r: fake_path(r) / f"{g}_fake_B.png"))
            if n in sc:
                cols.append((f"scratch {n}", lambda g, r=sc[n]: fake_path(r) / f"{g}_fake_B.png"))
        grid(cols + [real], "grid_ft_vs_scratch.png", "Fine-tuning vs from scratch : meilleur checkpoint (LPIPS test)")
    # ablation des pertes (Table 1 du papier) : toutes les images
    abl = [(INIT_LABEL[i], r) for i, n, r in runs if n == max(ns)]
    if any(i.startswith("scratch_") for i, _, _ in runs):
        cols = [edge] + [(t, lambda g, r=r: fake_path(r) / f"{g}_fake_B.png") for t, r in abl] + [real]
        grid(cols, "grid_ablation.png", "Ablation des pertes, toutes les images : meilleur checkpoint (LPIPS test)")


if __name__ == "__main__":
    main()
