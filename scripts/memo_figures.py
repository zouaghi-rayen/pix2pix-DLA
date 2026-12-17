"""
Figures et statistiques du mémo : from scratch vs fine-tuning, ablation des pertes.

Usage (après compute_metrics.py) : python scripts/memo_figures.py
Tout est calculé au DERNIER checkpoint : budget d'itérations égal, aucune sélection sur le test.
Sorties : metrics/memo/{fig1_taille,fig2_ablation,fig3_grille_ablation,fig4_grille_ft_scratch,fig5_convergence,fig6_pertes,fig7_surapprentissage}.png,
          metrics/memo/{resume,tests_apparies}.csv
"""
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

from plot_metrics import plt, read_csv, save

OUT = Path("metrics/memo")
RESULTS = Path("results")
NS = {"50": 50, "100": 100, "200": 200, "all": 371}
FT, SC, L1, CGAN = "#257de0", "#f47230", "#00b894", "#f2a600"
MAIN = [("lpips", "LPIPS (↓)"), ("ssim_mask", "SSIM, monstre (↑)"), ("deltaE_mask", "ΔE couleur, monstre (↓)")]
ABL = [("tuxemon_scratch_all_L1", "L1 seule", L1), ("tuxemon_scratch_all_cGAN", "cGAN seul", CGAN),
       ("tuxemon_scratch_all", "L1 + cGAN", SC)]
TESTED = ["lpips", "ssim_mask", "psnr_mask", "l1_mask", "deltaE_mask", "edge_f1", "sat_fake_mask"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3", "axes.axisbelow": True, "font.size": 10})

rng = np.random.default_rng(0)


def ci95(x):
    """IC 95 % de la moyenne, bootstrap sur les images de test."""
    b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}  # run -> epoch -> image -> ligne
    for r in read_csv("metrics/per_image.csv"):
        data.setdefault(r["run"], {}).setdefault(int(r["epoch"]), {})[r["image"]] = r
    names = sorted(data["tuxemon_scratch_all"][100])
    last = {r: max(e) for r, e in data.items()}
    for r in data:
        assert sorted(data[r][last[r]]) == names, f"{r} : images de test différentes"

    def v(run, m, epoch=None):
        return np.array([float(data[run][epoch or last[run]][n][m]) for n in names])

    # tableau récapitulatif
    runs = ["baseline"] + [f"tuxemon_{k}_{n}" for k in ("ft", "scratch") for n in NS] + [ABL[0][0], ABL[1][0]]
    with open(OUT / "resume.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "epoch"] + TESTED)
        w.writerows([r, last[r]] + [f"{v(r, m).mean():.4f}" for m in TESTED] for r in runs)

    # tests appariés (même image, deux modèles)
    pairs = [(f"tuxemon_scratch_{n}", f"tuxemon_ft_{n}") for n in NS]
    pairs += [("tuxemon_scratch_100", "tuxemon_ft_all"), (ABL[2][0], ABL[0][0]), (ABL[2][0], ABL[1][0]), (ABL[0][0], ABL[1][0])]
    with open(OUT / "tests_apparies.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["A", "B", "metrique", "A_moins_B", "ic95_bas", "ic95_haut", "p_wilcoxon", "images_A_inferieur_a_B"])
        for a, b in pairs:
            for m in TESTED:
                d = v(a, m) - v(b, m)
                lo, hi = ci95(d)
                w.writerow([a, b, m, f"{d.mean():.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{wilcoxon(d).pvalue:.1e}", int((d < 0).sum())])

    # 1. taille du jeu d'entraînement
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (m, lab) in zip(axes, MAIN):
        for kind, c, name, dx in (("ft", FT, "fine-tuning", 0.97), ("scratch", SC, "from scratch", 1.03)):
            xs = [v(f"tuxemon_{kind}_{n}", m) for n in NS]
            mu = np.array([x.mean() for x in xs])
            ci = np.array([ci95(x) for x in xs]).T
            ax.errorbar(np.array(list(NS.values())) * dx, mu, yerr=[mu - ci[0], ci[1] - mu], color=c, marker="o", ms=7,
                        lw=2, elinewidth=1, label=name)
        ax.set_xscale("log"); ax.set_xticks(list(NS.values()), list(NS.values())); ax.minorticks_off()
        ax.set(title=lab, xlabel="images d'entraînement (log)")
    axes[0].legend(frameon=False)
    fig.suptitle("From scratch vs fine-tuning, à nombre d'itérations égal (moyenne et IC 95 %, 41 images de test)")
    save(fig, OUT, "fig1_taille.png")

    # 2. ablation des pertes
    cols = MAIN + [("sat_fake_mask", "Saturation, monstre (≈ vrais)")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    for ax, (m, lab) in zip(axes, cols):
        for i, (r, _, c) in enumerate(ABL):
            x = v(r, m)
            lo, hi = ci95(x)
            ax.bar(i, x.mean(), width=0.6, color=c)
            ax.errorbar(i, x.mean(), yerr=[[x.mean() - lo], [hi - x.mean()]], color="#0b0b0b", lw=1)
            ax.text(i, hi, f"{x.mean():.3g}", ha="center", va="bottom")
        if m == "sat_fake_mask":
            ax.axhline(v(ABL[0][0], "sat_real_mask").mean(), ls="--", color="#0b0b0b", lw=1, label="vrais sprites")
            ax.legend(loc="lower center", facecolor="white", framealpha=1)
        ax.margins(y=0.12)
        ax.set_xticks(range(3), [t for _, t, _ in ABL]); ax.set_title(lab); ax.grid(axis="x", visible=False)
    fig.suptitle("Ablation des pertes, from scratch, 371 images (moyenne et IC 95 %, 41 images de test)")
    save(fig, OUT, "fig2_ablation.png")

    def fake(r, g):
        d = RESULTS / f"{r}_epochs/{r}"
        e = d / f"test_{last[r]}"
        return (e if e.exists() else d / "test_latest") / f"images/{g}_fake_B.png"  # latest = dernière epoch

    # grilles : monstres choisis par quantile de difficulté (LPIPS moyen des runs affichés), pas à la main
    def grid(cols, name, title):
        diff = np.mean([v(r, "lpips") for r, _ in cols], axis=0)
        order = np.argsort(diff)
        pick = [names[order[round(q * (len(names) - 1))]] for q in (0.1, 0.3, 0.5, 0.7, 0.9)]
        ref = RESULTS / "tuxemon_scratch_all_epochs/tuxemon_scratch_all/test_100/images"
        paths = [("contour (entrée)", lambda g: ref / f"{g}_real_A.png")]
        paths += [(t, lambda g, r=r: fake(r, g)) for r, t in cols]
        paths.append(("vrai sprite", lambda g: ref / f"{g}_real_B.png"))
        fig, axes = plt.subplots(len(pick), len(paths), figsize=(2 * len(paths), 2 * len(pick) + 0.6))
        for row, g in zip(axes, pick):
            for ax, (t, p) in zip(row, paths):
                ax.imshow(Image.open(p(g)).convert("RGB"), interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.spines[:].set_visible(True)
                if g == pick[0]:
                    ax.set_title(t)
            row[0].set_ylabel(g.removesuffix("-sheet"))
        fig.suptitle(title + "\n(du plus facile en haut au plus difficile en bas)")
        save(fig, OUT, name)
        print("    monstres :", pick)

    grid([(r, t) for r, t, _ in ABL], "fig3_grille_ablation.png", "Ablation des pertes, from scratch, 371 images")
    grid([(f"tuxemon_{k}_{n}", f"{t}, {NS[n]}") for n in ("50", "all") for k, t in (("ft", "fine-tuning"), ("scratch", "scratch"))],
         "fig4_grille_ft_scratch.png", "Fine-tuning vs from scratch, 50 et 371 images")

    # 5. convergence en itérations (les epochs ne sont pas comparables entre tailles)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, n in zip(axes, ("50", "all")):
        for kind, c, name in (("ft", FT, "fine-tuning"), ("scratch", SC, "from scratch")):
            r = f"tuxemon_{kind}_{n}"
            es = sorted(data[r])
            ax.plot([e * NS[n] for e in es], [v(r, "lpips", e).mean() for e in es], color=c, lw=2, marker="o", ms=5, label=name)
        ax.set(title=f"{NS[n]} images", xlabel="itérations"); ax.set_ylim(0, 0.2)
    axes[0].set_ylabel("LPIPS sur le test (↓)"); axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Convergence")
    save(fig, OUT, "fig5_convergence.png")

    # 6. pertes d'entraînement, 371 images
    pat = re.compile(r"epoch: (\d+), iters: (\d+).*G_GAN: ([\d.]+), G_L1: ([\d.]+), D_real: ([\d.]+), D_fake: ([\d.]+)")
    def losses(r):
        return np.array([[float(x) for x in m.groups()] for m in pat.finditer(Path(f"checkpoints/{r}/loss_log.txt").read_text())])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    panels = [(3, "G_L1 : erreur de couleur × 100 (↓)"), (2, "G_GAN : difficulté de G à tromper D"),
              (4, "D_real : erreur de D sur les vraies images"), (5, "D_fake : erreur de D sur les images générées")]
    for r, name, c in [("tuxemon_ft_all", "fine-tuning", FT)] + [(r, f"scratch, {t}", c) for r, t, c in ABL]:
        a = losses(r)
        it, k = (a[:, 0] - 1) * 371 + a[:, 1], len(a) // 20  # moyenne glissante sur 5 % du run
        for ax, (j, _) in zip(axes.flat, panels):
            if j == 3 and r.endswith("cGAN"):
                continue  # loggée à 0 car multipliée par lambda_L1 = 0
            ax.plot(it[k - 1:], np.convolve(a[:, j], np.ones(k) / k, "valid"), color=c, lw=2, label=name)
    for ax, (j, t) in zip(axes.flat, panels):
        ax.set_title(t); ax.set_ylim(bottom=0)
        ax.axvline(50 * 371, color="#666666", lw=1, ls=":")
        if j != 3:
            ax.axhline(np.log(2), color="#191919", lw=1, ls="--", label="D au hasard (ln 2)")
    for ax in axes[1]:
        ax.set_xlabel("itérations (pointillé : début de la baisse du learning rate)")
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Pertes d'entraînement lissées, 371 images")
    fig.tight_layout(); fig.savefig(OUT / "fig6_pertes.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    # 7. L1 entraînement vs test, même échelle [0, 1], image entière
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind, c, name in zip(axes, ("ft", "scratch"), (FT, SC), ("fine-tuning", "from scratch")):
        rs = [f"tuxemon_{kind}_{n}" for n in NS]
        tr = [losses(r)[-74:, 3].mean() / 200 for r in rs]  # 74 logs = 10 % du run ; /100 (lambda) et /2 ([-1,1] -> [0,1])
        te = [v(r, "l1").mean() for r in rs]
        for y, ls, lab in ((te, "-", "test"), (tr, "--", "entraînement")):
            ax.plot(list(NS.values()), y, color=c, lw=2, ls=ls, marker="o", label=lab)
        print("   ", name, "train", np.round(tr, 4), "test", np.round(te, 4))
        ax.set_xscale("log"); ax.set_xticks(list(NS.values()), list(NS.values())); ax.minorticks_off()
        ax.set(title=name, xlabel="images d'entraînement (log)", ylim=(0, 0.085)); ax.legend(frameon=False)
    axes[0].set_ylabel("L1, image entière (↓)")
    fig.suptitle("Surapprentissage : erreur à l'entraînement et sur le test en fin de run")
    save(fig, OUT, "fig7_surapprentissage.png")
    for r in ["tuxemon_ft_all"] + [x[0] for x in ABL]:
        a = losses(r); n = len(a)
        for lab, b in (("0-10%", a[:n // 10]), ("40-50%", a[4 * n // 10:n // 2]), ("90-100%", a[-n // 10:])):
            print("   ", r, lab, dict(zip(("G_GAN", "G_L1", "D_real", "D_fake"), b[:, 2:].mean(0).round(3).tolist())))


if __name__ == "__main__":
    main()
