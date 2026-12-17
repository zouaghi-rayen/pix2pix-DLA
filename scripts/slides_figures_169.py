"""
Grandes figures de la présentation 16:9 : diapo/figures/g_*.pdf, créées à leur taille réelle (textes lisibles du fond de la salle).

Usage (depuis la racine du repo) : python scripts/slides_figures_169.py
Mêmes données, mêmes poids et mêmes calculs que slides_figures.py ; aucun chiffre n'est tapé à la main.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interpret_gradcam as ig  # noqa: E402
import slides_figures as sf  # noqa: E402
from slides_figures import ABL, FT, INK, MUTED, NS, SC, Rectangle, ci95, fr, imgrid, load, plt, save, virgule  # noqa: E402

BRIQUE = "#b4480f"
H, D_ = Path.home(), Path.home() / "DLA_projet/DLA_DATA"
p = argparse.ArgumentParser()
p.add_argument("--data_root", type=Path, default=H / "DLA_DATA")
p.add_argument("--results", type=Path, nargs="+", default=[H / "DLA_DATA/results"])
p.add_argument("--metrics", type=Path, default=D_ / "metrics")
p.add_argument("--interp", type=Path, default=D_ / "interpretabilite")
p.add_argument("--dataset", type=Path, default=Path("datasets/tuxemon"))
p.add_argument("--out", type=Path, default=Path("diapo/figures"))
a = p.parse_args()
sf.setup()
d, MAIN = sf.Data(a), "tuxemon_scratch_all"
A, B = (lambda n: d.img(MAIN, n, "real_A")), (lambda n: d.img(MAIN, n, "real_B"))

# 5. transfert : images, puis courbe LPIPS seule
base = d.folder("baseline")
rows = [[load(base / f"{n}_fake.png"), d.img("tuxemon_ft_all", n), d.img(MAIN, n), B(n)] for n in ("corvix-sheet", "vivitron-sheet")]
fig, _ = imgrid(rows, ["chaussures\ntel quel", "chaussures\naffiné", "de zéro", "cible"], None, w=0.99, fs=11)
save(fig, a, "g_transfert.pdf")


def courbe(m, titre, nom, size, y_ft, y_sc):
    fig, ax = plt.subplots(figsize=size)
    x = np.array(list(NS.values()))
    for kind, c, dx in (("ft", FT, 0.97), ("scratch", SC, 1.03)):
        v = [d.v(f"tuxemon_{kind}_{n}", m) for n in NS]
        mu, ci = np.array([i.mean() for i in v]), np.array([ci95(i) for i in v]).T
        ax.errorbar(x * dx, mu, yerr=[mu - ci[0], ci[1] - mu], color=c, marker="o", ms=6, lw=2.2, elinewidth=1)
    ax.set_xscale("log"); ax.set_xticks(x, x); ax.minorticks_off(); virgule(ax); ax.tick_params(labelsize=9.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_title(titre, fontsize=11); ax.set_xlabel("images d'entraînement", fontsize=10)
    ax.text(170, y_ft, "affiné", color=FT, fontsize=11, fontweight="bold"); ax.text(50, y_sc, "de zéro", color=SC, fontsize=11, fontweight="bold")
    save(fig, a, nom)


courbe("lpips", "LPIPS  ↓", "g_lpips.pdf", (1.75, 2.15), 0.185, 0.103)
courbe("deltaE_mask", "Erreur de couleur ΔE  ↓", "g_deltaE.pdf", (3.6, 2.1), 30.5, 22.5)

# 6. pertes : exemples médian et difficile (quantiles 50 et 90 % du LPIPS moyen), mesures sous chaque colonne
diff = np.mean([d.v(r, "lpips") for _, r in ABL], axis=0)
pick = [d.names[np.argsort(diff)[round(q * 40)]] for q in (0.5, 0.9)]
print("exemples des pertes :", pick)
fig, ax = imgrid([[A(n)] + [d.img(r, n) for _, r in ABL] + [B(n)] for n in pick], ["contour"] + [t for t, _ in ABL] + ["cible"], None, w=1.02, fs=12)
cible = d.sat(ABL[0][1])[1].mean()
for j, (l, s) in enumerate([("LPIPS  ↓", "saturation")] + [(fr(d.v(r, "lpips").mean(), 3), fr(d.sat(r)[0].mean(), 2)) for _, r in ABL] + [("", fr(cible, 2))]):
    gras = dict(fontweight="bold") if j else {}
    ax[1, j].text(0.5 if j else 0.98, -0.15, l, transform=ax[1, j].transAxes, ha="center" if j else "right", va="center", fontsize=12 if j else 10.5, color=INK, **gras)
    ax[1, j].text(0.5 if j else 0.98, -0.36, s, transform=ax[1, j].transAxes, ha="center" if j else "right", va="center", fontsize=12 if j else 10.5,
                  color=BRIQUE if j and abs(float(s.replace(",", ".")) - cible) > 0.05 else INK, **gras)
save(fig, a, "g_pertes.pdf")

# 8. niveaux du U-Net
run = MAIN
X = [ig.load(d.folder(run) / f"{n}_real_A.png") * 2 - 1 for n in d.names]
Y = [ig.load(d.folder(run) / f"{n}_real_B.png") for n in d.names]
g = ig.Probe(a.data_root / f"checkpoints/{run}/latest_net_G.pth", "cpu")
table, rows = ig.cut_table(g, ig.means_per_level(g, X)), []
for n in ("corvix-sheet", "vivitron-sheet"):
    x, r = X[d.names.index(n)], []
    with torch.no_grad():
        for c in (None, "32px", "<=16px"):
            g.edit = table[c] if c else {}
            r.append(ig.to_np(g(x)))
        g.edit = {}
    rows.append([ig.to_np((x + 1) / 2)] + r)
fig, ax = imgrid(rows, ["contour", "G complet", "sans skip 32 px", "sans le fond"], None, w=1.17, fs=10)
for j, t in ((2, "traits perdus"), (3, "couleurs perdues")):
    ax[-1, j].set_xlabel(t, fontsize=10, fontweight="bold", color=BRIQUE, labelpad=4)
save(fig, a, "g_unet.pdf")

# 9. ce que D accepte
cues, k = ig.read(a.interp / "indices_D.csv"), d.names.index("corvix-sheet")
with torch.no_grad():
    fake = g(X[k])
items = [("vrai sprite", "vrai sprite", Y[k]), ("teinte changee", "teinte changée", ig.recolor(Y[k], hue=120)),
         ("couleurs x0,5", "couleurs ternies", ig.recolor(Y[k], sat=0.5)), ("genere", "image générée", fake)]
fig, axes = imgrid([[ig.to_np(t) for *_, t in items]], [t for _, t, _ in items], None, w=1.42, fs=13)
for ax, (q, *_) in zip(axes[0], items):
    v = ig.col(cues, "score_D", run=run, entree=q).mean()
    ax.set_xlabel(("+" if v > 0 else "") + fr(v, 1), fontsize=24, fontweight="bold", color=FT if v > 0 else BRIQUE, labelpad=7)
save(fig, a, "g_scores_D.pdf")

# 11. zones de D
y = B("vivicinder-sheet")
fig, axes = plt.subplots(1, 4, figsize=(5.75, 1.42))
for ax, rf in zip(axes, (1, 16, 70, 286)):
    z, c = max(rf, 5), 138                                # 1 px agrandi à 5 px pour être visible
    ax.imshow(y, interpolation="nearest", alpha=1 if rf > 256 else 0.45); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    if rf < 256:
        ax.imshow(y, interpolation="nearest").set_clip_path(Rectangle((c - z / 2, c - z / 2), z, z, transform=ax.transData))
        ax.add_patch(Rectangle((c - z / 2, c - z / 2), z, z, fill=False, ec=SC, lw=2))
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(SC if rf > 256 else "#c9ccd0"); s.set_linewidth(2.4 if rf > 256 else 0.6)
    ax.set_title(f"{rf} × {rf}", fontsize=13, fontweight="bold", pad=4)
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.06)
save(fig, a, "g_zones_D.pdf")

# 12. couleur ambiguë
for q, n in (("real_A", "contour"), ("fake_B", "sortie"), ("real_B", "cible")):
    sf.single(a, d.img(MAIN, "pearamanca-sheet", q), f"ex_pearamanca_{n}.pdf")

# 7. pertes pendant l'entraînement (journaux loss_log.txt), moyenne glissante sur 5 epochs. Valeurs enregistrées toutes les 50 itérations (une image) ;
# G_L1 est enregistrée multipliée par lambda = 100, d'où la division ; G_GAN et D ne sont pas pondérées (BCE moyenne sur les zones). Pointillés : fin du pas constant.
pat = re.compile(r"epoch: (\d+), iters: \d+.*?G_GAN: ([\d.]+), G_L1: ([\d.]+), D_real: ([\d.]+), D_fake: ([\d.]+)")
logs = {t: np.array([[float(v) for v in m.groups()] for m in pat.finditer((a.data_root / f"checkpoints/{r}/loss_log.txt").read_text())]) for t, r in ABL}
COL = {"L1": "#0b7a5c", "cGAN": FT, "L1 + cGAN": SC}
fig, axes = plt.subplots(1, 3, figsize=(5.75, 1.8))
for ax, titre, f, qui in ((axes[0], "Erreur L1 de G", lambda q: q[:, 2] / 100, ("L1", "L1 + cGAN")),
                          (axes[1], "Perte adverse de G", lambda q: q[:, 1], ("cGAN", "L1 + cGAN")),
                          (axes[2], "Perte de D", lambda q: (q[:, 3] + q[:, 4]) / 2, ("cGAN", "L1 + cGAN"))):
    for t in qui:
        q = logs[t]; v = f(q); ep = np.arange(1, 101)
        m = np.array([v[(q[:, 0] > e - 5) & (q[:, 0] <= e)].mean() for e in ep])
        ax.plot(ep, m, color=COL[t], lw=2)
        print("  ", titre, t, "epochs 1-5", round(m[4], 3), "fin", round(m[-1], 3))
    ax.axvline(50, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=0)
    ax.set_title(titre, fontsize=11); ax.set_xlabel("epoch", fontsize=9.5); ax.set_ylim(0); ax.tick_params(labelsize=8.5); virgule(ax)
fig.tight_layout(w_pad=1.2)
fig.legend([plt.Line2D([], [], color=c, lw=2.4) for c in COL.values()], COL, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.07), frameon=False, fontsize=10.5)
save(fig, a, "g_courbes_pertes.pdf")
