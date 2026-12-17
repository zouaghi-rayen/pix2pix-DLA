"""
Figures et tableaux de la présentation : diapo/figures/*.pdf et *.tex.

Tout est calculé à partir des CSV, des images de test et des poids existants ; aucun chiffre n'est tapé à la main.
Les runs à 3 graines (scripts/patchgan_seeds.sl) sont pris en compte dès qu'ils sont dans --metrics et --results ;
sinon leurs fichiers ne sont pas créés et presentation.tex affiche un emplacement « pending ».

Usage (depuis la racine du repo) :
  python scripts/slides_figures.py                        # tout
  python scripts/slides_figures.py --only patch loss      # après l'arrivée des 15 runs
  python scripts/slides_figures.py --only patch loss --seeds 42 123    # si une graine manque (n = 2 affiché)
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_metrics import MASK_THR, load, saturation  # noqa: E402
from inference_diversity import ci95  # noqa: E402

HOME = Path.home()
FT, SC, INK, MUTED, GRID = "#257de0", "#f47230", "#1c1f23", "#5b6169", "#e4e6e8"
DARK_THR = 30 / 255        # en dessous : trait noir, saturation sans signification
NS = {"50": 50, "100": 100, "200": 200, "all": 371}
ABL = [("L1", "tuxemon_scratch_all_L1"), ("cGAN", "tuxemon_scratch_all_cGAN"), ("L1 + cGAN", "tuxemon_scratch_all")]
PATCH = [("D1", "1", "0.01 M", "0.39"), ("D16", "16", "0.14 M", "0.65"), ("D70", "70", "2.77 M", "0.66"),
         ("D286", "286", "11.16 M", "0.42")]   # params comptés sur networks.define_D ; dernière colonne : Table 3 du papier


def fr(x, k):
    """Nombre avec virgule décimale et vrai signe moins."""
    return f"{x:.{k}f}".replace(".", ",").replace("-", "−")


def virgule(ax, which="y"):
    for w in which:
        getattr(ax, f"{w}axis").set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def setup():
    for s in ("regular", "bold", "italic"):
        for p in (HOME / ".TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre").glob(f"texgyreheros-{s}.otf"):
            font_manager.fontManager.addfont(p)
    plt.rcParams.update({"font.family": ["TeX Gyre Heros", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42, "axes.edgecolor": "#b8bcc0",
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "axes.linewidth": 0.7, "grid.linewidth": 0.6})


class Data:
    def __init__(self, a):
        self.a, self.rows = a, {}
        with open(a.metrics / "per_image.csv") as fh:
            for r in csv.DictReader(fh):
                self.rows.setdefault(r["run"], {}).setdefault(int(r["epoch"]), {})[r["image"]] = r
        self.names = sorted(self.rows["tuxemon_scratch_all"][100])

    def v(self, run, m):
        """Valeurs par image au dernier checkpoint (jamais le « meilleur » sur le test)."""
        if m == "sat":
            return self.sat(run)[0]
        e = self.rows[run]
        return np.array([float(e[max(e)][n][m]) for n in self.names])

    def folder(self, run):
        for root in self.a.results:
            if run == "baseline" and (d := root / "baseline/edges2shoes_pretrained/test_latest/images").exists():
                return d
            d = root / f"{run}_epochs/{run}"
            for t in (f"test_{max(self.rows[run])}", "test_latest"):
                if (d / t).exists():
                    return d / t / "images"
        raise FileNotFoundError(run)

    def img(self, run, name, kind="fake_B"):
        return load(self.folder(run) / f"{name}_{kind}.png")

    def sat(self, run):
        """Saturation moyenne des pixels du monstre hors trait noir (sortie, vrai sprite)."""
        out = []
        for n in self.names:
            real = load(self.a.dataset / "B/test" / f"{n}.png")
            m = (real.min(-1) < MASK_THR / 255) & (real.max(-1) >= DARK_THR)
            fake = load(self.folder(run) / f"{n}_fake.png") if run == "baseline" else self.img(run, n)
            out.append((saturation(fake, m), saturation(real, m)))
        return np.array(out).T


def save(fig, a, name):
    fig.savefig(a.out / name, bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("  ", a.out / name)


def imgrid(rows, titles, labels, w=0.95, fs=7.5):
    """Grille d'images ; les cases None restent vides."""
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(w * len(rows[0]), w * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True); s.set_color("#c9ccd0"); s.set_linewidth(0.6)
            if im is None:
                ax.set_visible(False)
            else:
                ax.imshow(im, interpolation="nearest")
            if i == 0 and titles:
                ax.set_title(titles[j], fontsize=fs, pad=3)
            if j == 0 and labels:
                ax.set_ylabel(labels[i], fontsize=fs, color=INK)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.05, hspace=0.05)
    return fig, axes


def single(a, im, name):
    fig = plt.figure(figsize=(1.2, 1.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.imshow(im, interpolation="nearest")
    fig.savefig(a.out / name, dpi=300); plt.close(fig)


def tex(a, name, lines):
    (a.out / name).write_text("% généré par scripts/slides_figures.py\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("  ", a.out / name)


# ------------------------------------------------------------------ figures des slides
def examples(d, a):
    """Vignettes isolées : titre, schéma de la méthode, pipeline (modèle principal L1 + cGAN, 371 images)."""
    for n in ["vivicinder-sheet"] + [c + "-sheet" for c in a.creatures[:2]]:
        s = n.split("-")[0]
        for k, f in (("real_A", "edges"), ("fake_B", "generated"), ("real_B", "target")):
            single(a, d.img("tuxemon_scratch_all", n, k), f"ex_{s}_{f}.pdf")


def transfer(d, a):
    """Cas pratique et transfert : edges2shoes sans ré-entraînement, puis taille du jeu de données."""
    n = [x + "-sheet" for x in a.creatures[:2]]
    base = d.folder("baseline")
    rows = [[d.img("tuxemon_scratch_all", k, "real_A"), load(base / f"{k}_fake.png"), d.img("tuxemon_ft_all", k),
             d.img("tuxemon_scratch_all", k), d.img("tuxemon_scratch_all", k, "real_B")] for k in n]
    fig, _ = imgrid(rows, ["croquis", "edges2shoes\ntel quel", "edges2shoes\naffiné", "entraîné\nde zéro", "cible"], None, w=0.8, fs=7.5)
    save(fig, a, "transfer_grid.pdf")
    x = np.array(list(NS.values()))
    for name, shape, size in (("transfer.pdf", (2, 1), (2.35, 3.1)), ("transfer_large.pdf", (1, 2), (4.3, 1.9))):   # colonne (16:9) ou largeur (4:3)
        fig, axes = plt.subplots(*shape, figsize=size, sharex=True)
        for ax, (m, t) in zip(axes, (("lpips", "LPIPS  ↓"), ("deltaE_mask", "Écart de couleur ΔE  ↓"))):
            for kind, c, dx in (("ft", FT, 0.97), ("scratch", SC, 1.03)):
                v = [d.v(f"tuxemon_{kind}_{n}", m) for n in NS]
                mu, ci = np.array([i.mean() for i in v]), np.array([ci95(i) for i in v]).T
                ax.errorbar(x * dx, mu, yerr=[mu - ci[0], ci[1] - mu], color=c, marker="o", ms=4.5, lw=1.6, elinewidth=0.8)
            ax.set_xscale("log"); ax.set_xticks(x, x); ax.minorticks_off(); ax.set_title(t, fontsize=8); virgule(ax)
            if shape[0] == 1 or ax is axes[1]:
                ax.set_xlabel("images d'entraînement")
        axes[0].text(195, 0.186, "affiné", color=FT, fontsize=8, fontweight="bold")
        axes[0].text(52, 0.106, "de zéro", color=SC, fontsize=8, fontweight="bold")
        fig.tight_layout(h_pad=0.8)
        save(fig, a, name)


def loss(d, a):
    """Slide 5 : exemples (quantiles de difficulté 10, 50 et 90 %, comme fig3), tableau à une graine, tableau à 3 graines."""
    diff = np.mean([d.v(r, "lpips") for _, r in ABL], axis=0)
    pick = [d.names[np.argsort(diff)[round(q * 40)]] for q in (0.1, 0.5, 0.9)]
    rows = [[d.img(ABL[0][1], n, "real_A")] + [d.img(r, n) for _, r in ABL] + [d.img(ABL[0][1], n, "real_B")] for n in pick]
    fig, _ = imgrid(rows, ["croquis", "L1", "cGAN", "L1 + cGAN", "cible"], None, w=0.74)
    save(fig, a, "loss_grid.pdf")
    out = []
    for t, r in ABL:
        out.append(f"{t} & {fr(d.v(r, 'lpips').mean(), 3)} & {fr(d.v(r, 'deltaE_mask').mean(), 1)} & {fr(d.v(r, 'sat').mean(), 2)} \\\\")
    tex(a, "loss_table.tex", out + ["\\midrule", f"Cible & -- & -- & {fr(d.sat(ABL[0][1])[1].mean(), 2)} \\\\"])
    runs = {"L1": "L1", "L1 + cGAN": "D70"}
    val = {t: seeds(d, a, c) for t, c in runs.items()}
    if all(v is not None for v in val.values()):
        tex(a, "loss_seeds.tex", [f"{t} & {pm(v, 'lpips', 3)} & {pm(v, 'deltaE_mask', 1)} & {pm(v, 'sat', 2)} \\\\" for t, v in val.items()])


def seeds(d, a, conf):
    """{métrique: moyenne sur les 41 images, une valeur par graine} ; None si un run manque à l'epoch 100."""
    runs = [f"tuxemon_scratch_all_{conf}_s{s}" for s in a.seeds]
    if any(100 not in d.rows.get(r, {}) or len(d.rows[r][100]) != 41 for r in runs):
        return None
    return {m: np.array([d.v(r, m).mean() for r in runs]) for m in ("lpips", "ssim_mask", "deltaE_mask", "edge_f1", "sat")}


def pm(v, m, k):
    return f"{fr(v[m].mean(), k)} $\\pm$ {fr(v[m].std(ddof=1), k)}"


def patch(d, a):
    """Slide 7 : champs réceptifs, puis résultats par graine si les runs sont là."""
    y = d.img("tuxemon_scratch_all", a.show[0], "real_B")
    fig, axes = plt.subplots(1, 4, figsize=(5.2, 1.28))
    for ax, (_, rf, par, acc) in zip(axes, PATCH):
        ax.imshow(y, interpolation="nearest", alpha=0.45); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        k, c = int(rf), 138
        lo, hi = max(c - k / 2, 0), min(c + k / 2, 255)
        if k < 256:
            z = max(k, 5)                                     # 1 px agrandi à 5 px pour être visible
            ax.imshow(y, interpolation="nearest", clip_path=None, extent=None).set_clip_path(
                Rectangle((c - z / 2, c - z / 2), z, z, transform=ax.transData))
            ax.add_patch(Rectangle((c - z / 2, c - z / 2), z, z, fill=False, ec=SC, lw=1.5))
        else:
            ax.imshow(y, interpolation="nearest")
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(SC if k > 256 else "#c9ccd0"); s.set_linewidth(1.8 if k > 256 else 0.6)
        ax.set_title(f"{rf} × {rf}", fontsize=8.5, fontweight="bold", pad=3)
        ax.set_xlabel(f"D : {par.replace('.', ',')} de paramètres", fontsize=7, labelpad=3)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.12)
    save(fig, a, "receptive_fields.pdf")

    val = [seeds(d, a, c) for c, *_ in PATCH]
    if any(v is None for v in val):
        return print("   runs à plusieurs graines absents ou incomplets : emplacements « pending » conservés")
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.5))
    for ax, (m, t) in zip(axes, (("lpips", "LPIPS  ↓"), ("deltaE_mask", "ΔE  ↓"), ("sat", "Saturation"))):
        for i, v in enumerate(val):
            ax.plot([i - 0.18] * len(v[m]), v[m], "o", ms=2.6, color=MUTED, alpha=0.8, mew=0)
            ax.errorbar(i + 0.12, v[m].mean(), yerr=v[m].std(ddof=1), fmt="o", ms=4.2, color=FT, elinewidth=1.2)
        if m == "sat":
            ax.axhline(d.sat("tuxemon_scratch_all")[1].mean(), color=INK, lw=0.8, ls="--")
            ax.annotate("cible", (3.4, d.sat("tuxemon_scratch_all")[1].mean()), (0, 2), textcoords="offset points", ha="right", fontsize=6)
        ax.set_xticks(range(4), [p[1] for p in PATCH], fontsize=6.5); ax.tick_params(axis="y", labelsize=6.5)
        ax.set_title(t, fontsize=7.5); ax.set_xlim(-0.6, 3.6); virgule(ax)
    axes[1].set_xlabel("champ réceptif de D (px)", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    save(fig, a, "patch_seeds.pdf")
    rows = [[d.img("tuxemon_scratch_all", n, "real_A")] + [d.img(f"tuxemon_scratch_all_{c}_s{a.seeds[0]}", n) for c, *_ in PATCH]
            + [d.img("tuxemon_scratch_all", n, "real_B")] for n in a.show[:2]]
    fig, _ = imgrid(rows, ["croquis"] + [p[1] for p in PATCH] + ["cible"], None, w=0.45, fs=6.5)
    save(fig, a, "patch_grid.pdf")
    tex(a, "patch_n.tex", [f"\\def\\nseeds{{{len(a.seeds)}}}"])
    out = []
    for c, t in [(p[0], f"${p[1]}\\times{p[1]}$, L1 + cGAN") for p in PATCH] + [("L1", "$70\\times70$, L1 seule")]:
        v = seeds(d, a, c)
        if v is None:
            continue
        for i, s in enumerate(a.seeds):
            out.append(f"{t if i == 0 else ''} & {s} & {fr(v['lpips'][i], 4)} & {fr(v['ssim_mask'][i], 3)} & {fr(v['deltaE_mask'][i], 2)} & {fr(v['edge_f1'][i], 3)} & {fr(v['sat'][i], 3)} \\\\")
        out.append("\\addlinespace[1pt]")
    tex(a, "seeds_table.tex", out)


def interpret(d, a):
    """Ce que font G et D. Les mesures viennent des CSV de interpret_gradcam.py, interpret_occlusion.py et interpret_occlusion_douce.py."""
    import torch
    import interpret_gradcam as ig
    import interpret_occlusion as oc
    import interpret_occlusion_douce as od
    run = "tuxemon_scratch_all"
    src, ci = d.folder(run), lambda v: 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    X = [ig.load(src / f"{n}_real_A.png") * 2 - 1 for n in d.names]
    Y = [ig.load(src / f"{n}_real_B.png") for n in d.names]
    xy = lambda n: (X[d.names.index(n + "-sheet")], Y[d.names.index(n + "-sheet")])
    g = ig.Probe(a.data_root / f"checkpoints/{run}/latest_net_G.pth", "cpu")

    # 1. niveaux du U-Net
    table, rows = ig.cut_table(g, ig.means_per_level(g, X)), []
    for n in a.creatures[:2]:
        x, r = xy(n)[0], []
        with torch.no_grad():
            for c in (None, "32px", "<=16px"):
                g.edit = table[c] if c else {}
                r.append(ig.to_np(g(x)))
            g.edit = {}
        rows.append([ig.to_np((x + 1) / 2)] + r)
    fig, axes = imgrid(rows, ["croquis", "G complet", "sans la connexion\n32 px", "sans les niveaux\nprofonds (≤ 16 px)"], None, w=1.3, fs=8.5)
    for j, t in ((2, "les traits se perdent"), (3, "les couleurs se perdent")):
        axes[-1, j].set_xlabel(t, fontsize=8.5, fontweight="bold", color="#b4480f", labelpad=4)
    save(fig, a, "cut_grid.pdf")
    cuts = ig.read(a.interp / "coupures.csv")
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    for key, c, lab, mk in (("dL", FT, "luminosité (traits, ombres)", "o"), ("dab", SC, "couleur", "s")):
        v = [ig.col(cuts, key, run=run, coupure=l) for l in ig.LEVELS]
        ax.errorbar(range(len(v)), [i.mean() for i in v], yerr=[ci(i) for i in v], color=c, marker=mk, ms=3.6, lw=1.5, elinewidth=0.8, label=lab)
    ax.set_xticks(range(len(ig.LEVELS)), [l[:-2] for l in ig.LEVELS]); ax.set_ylim(0, 33)
    ax.set_xlabel("niveau retiré de G (px)"); ax.set_ylabel("changement (CIELAB)")
    ax.legend(frameon=False, fontsize=7, loc="upper right", borderaxespad=0)
    save(fig, a, "cut_curve.pdf")

    # 2. occlusion à la gomme douce : haut de la créature, zone de 64 px
    norm, rows = oc.FrozenNorm(g), []
    for n in a.creatures:
        x, y = xy(n)
        m = ig.monster(y)[0, 0].numpy()
        i = int(np.clip(np.where(m.any(1))[0][0] + 4, 0, 192))
        j = int(np.clip(np.where(m[i:i + 48].any(0))[0].mean() - 32, 0, 192))
        z = od.erase(x, od.mask(i, j, "douce", 64, 36))
        with torch.no_grad():
            norm.mode = "mesure"; b = g(x)
            norm.mode = "figee"; o = g(z)
            norm.mode = "libre"
        rows.append((i, j, [ig.to_np((x + 1) / 2), ig.to_np(b), ig.to_np((z + 1) / 2), ig.to_np(o)]))
    fig, axes = imgrid([r[2] for r in rows], ["croquis", "sortie de G", "croquis effacé\n(zone pointillée)", "nouvelle sortie"], None, w=1.0, fs=8)
    for (i, j, _), ax in zip(rows, axes[:, 2]):              # repère sur le croquis seulement, jamais sur les couleurs
        ax.add_patch(Rectangle((j, i), 64, 64, fill=False, ec=MUTED, lw=0.7, ls=(0, (3, 2))))
    save(fig, a, "occlusion_grid.pdf")
    occ = ig.read(a.interp / "occlusion_G_douce.csv")
    labs = ["dans la zone", "1-16", "17-32", "33-64", "65-128", "> 128"]
    fig, ax = plt.subplots(figsize=(2.3, 1.9))
    v = [ig.col(occ, "dab", gomme="douce", distance=k) for k in labs]
    ax.barh(range(6), [i.mean() for i in v], color=SC, height=0.62)
    for i, q in enumerate(v):
        ax.errorbar(q.mean(), i, xerr=ci(q), color=INK, elinewidth=0.8)
        ax.annotate(fr(q.mean(), 1), (q.mean() + ci(q), i), (3, 0), textcoords="offset points", va="center", fontsize=7.5)
    ax.set_yticks(range(6), ["zone effacée", "1 à 16 px", "17 à 32 px", "33 à 64 px", "65 à 128 px", "> 128 px"], color=INK)
    ax.invert_yaxis(); ax.grid(False); ax.spines[["left", "bottom"]].set_visible(False); ax.set_xticks([])
    ax.set_xlim(0, v[0].mean() * 1.35)
    save(fig, a, "occlusion_curve.pdf")
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    for kind, c, lab, mk in (("nette", MUTED, "carré blanc net", "D"), ("douce", SC, "gomme douce", "s")):
        v = [ig.col(occ, "dab", gomme=kind, distance=k) for k in labs]
        ax.errorbar(range(6), [i.mean() for i in v], yerr=[ci(i) for i in v], color=c, marker=mk, ms=3.6, lw=1.5, elinewidth=0.8, label=lab)
    ax.set_xticks(range(6), ["zone", "1-16", "17-32", "33-64", "65-128", "> 128"]); ax.set_ylim(0); ax.legend(frameon=False, fontsize=7)
    ax.set_xlabel("distance à la zone effacée (px)"); ax.set_ylabel("couleur modifiée (ab)")
    save(fig, a, "occlusion_controle.pdf")
    n = a.creatures[0]; x, y = xy(n); i, j, _ = rows[0]
    with torch.no_grad():
        norm.mode = "mesure"; g(x)
        norm.mode = "figee"
        p = [ig.to_np((x + 1) / 2)] + [ig.to_np(t) for k in ("nette", "douce") for q in [od.erase(x, od.mask(i + 8, j + 8, k))] for t in ((q + 1) / 2, g(q))]
        norm.mode = "libre"
    fig, _ = imgrid([p[1:3], p[3:5]], ["croquis effacé", "sortie de G"], ["carré net", "gomme douce"], w=1.0, fs=8)
    save(fig, a, "occlusion_controle_grid.pdf")

    # 3. ce que D récompense : les images elles-mêmes, avec leur score moyen
    cues, (x, y) = ig.read(a.interp / "indices_D.csv"), xy(a.creatures[0])
    with torch.no_grad():
        fake = g(x)
    items = [("vrai sprite", "vrai sprite", y), ("teinte changee", "teinte changée", ig.recolor(y, hue=120)),
             ("couleurs x0,5", "couleurs ternies", ig.recolor(y, sat=0.5)), ("genere", "image générée", fake)]
    fig, axes = imgrid([[ig.to_np(t) for *_, t in items]], [t for _, t, _ in items], None, w=1.4, fs=9)
    for ax, (k, *_ ) in zip(axes[0], items):
        v = ig.col(cues, "score_D", run=run, entree=k)
        ax.set_xlabel(("+" if v.mean() > 0 else "") + fr(v.mean(), 1), fontsize=15, fontweight="bold", color=FT if v.mean() > 0 else "#b4480f", labelpad=5)
    save(fig, a, "d_scores.pdf")

    # annexes : Grad-CAM de D, occlusion de D par échange
    show3 = [c + "-sheet" for c in ("vivicinder", "furnursus", "abesnaki")]
    P = ig.figure_D(argparse.Namespace(data_root=a.data_root, device="cpu", show=show3), d.names, X, Y, run)
    keys = [("faux", "générée"), ("patch faux", "décision de D\npar zone"), ("cam faux", "Grad-CAM\n« faux »"),
            ("vrai", "vraie"), ("patch vrai", "décision de D\npar zone"), ("cam vrai", "Grad-CAM\n« vrai »")]
    fig, _ = imgrid([[P[n][k] for k, _ in keys] for n in show3], [t for _, t in keys], None, w=0.78, fs=7)
    save(fig, a, "gradcam_D.pdf")
    maps = np.load(a.interp / "occlusion_cartes.npz")
    rows = [[P[n]["faux"], oc.signed(torch.from_numpy(P[n]["faux"]).permute(2, 0, 1)[None], oc.pixel_map(maps[f"{run}|{n}|D genere echange"]), 2),
             P[n]["vrai"], oc.signed(torch.from_numpy(P[n]["vrai"]).permute(2, 0, 1)[None], oc.pixel_map(maps[f"{run}|{n}|D vrai echange"]), 2)] for n in show3]
    fig, _ = imgrid(rows, ["générée", "zone remplacée\npar la vraie", "vraie", "zone remplacée\npar la générée"], None, w=0.95, fs=7.5)
    save(fig, a, "occlusion_D.pdf")


def diversity(d, a):
    """Slide 8 : sorties réelles de inference_diversity.py (sorties.npz, diversite.csv)."""
    with open(a.div / "diversite.csv") as fh:
        rows = list(csv.DictReader(fh))
    val = lambda r, c: np.array([float(x[c]) for x in rows if x["run"] == r])
    z, names = np.load(a.div / "sorties.npz"), sorted({x["image"] for x in rows})
    n = names[int(np.argmax(np.mean([val(r, "div_deltaE") for _, r in ABL], axis=0)))]     # le plus variable des 41
    std = lambda r, k: z[f"{r}|{k}"].astype(float).std(0).mean(-1)
    top = max(std(r, n).max() for _, r in ABL)
    e, t = d.img(ABL[0][1], n, "real_A"), d.img(ABL[0][1], n, "real_B")
    g = [[(e if i == 0 else t if i == 1 else None)] + list(z[f"{r}|{n}"][:4]) + [plt.get_cmap("Blues")(std(r, n) / top)[..., :3]]
         for i, (_, r) in enumerate(ABL)]
    fig, ax = imgrid(g, ["croquis"] + [f"tirage {i}" for i in range(1, 5)] + ["variation"], None, w=0.66, fs=7)
    ax[1, 0].set_title("cible", fontsize=7, pad=3)
    for i, (lab, _) in enumerate(ABL):
        ax[i, 1].set_ylabel(lab, fontsize=7, color=INK, labelpad=2)
    for x in ax[:, 0]:
        b = x.get_position(); x.set_position([b.x0 - 0.045, b.y0, b.width, b.height])
    b = ax[1, 0].get_position(); ax[1, 0].set_position([b.x0, b.y0 - 0.07, b.width, b.height])
    save(fig, a, "diversity_grid.pdf")
    print(f"   diversité : sprite le plus variable = {n}, écart-type max {top:.0f}/255")

    fig, ax = plt.subplots(figsize=(2.15, 1.5))
    for i, (_, r) in enumerate(ABL):
        for c, col, mk in (("div_deltaE", FT, "o"), ("err_deltaE", MUTED, "D")):
            x = val(r, c); lo, hi = ci95(x)
            ax.plot([lo, hi], [i, i], color=col, lw=1.3); ax.plot(x.mean(), i, mk, color=col, ms=4.5)
            ax.annotate(fr(x.mean(), 1), (x.mean(), i), (0, 4.5), textcoords="offset points", ha="center", fontsize=7)
    ax.text(0.2, -0.62, "entre tirages", color=FT, ha="left", fontsize=7, fontweight="bold")
    ax.text(21.5, -0.62, "à la cible", color=MUTED, ha="center", fontsize=7, fontweight="bold")
    ax.set_yticks(range(3), [t for t, _ in ABL], color=INK); ax.set_ylim(2.5, -0.9); ax.set_xlim(0, 30)
    ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); ax.set_xlabel("écart de couleur ΔE")
    save(fig, a, "diversity_chart.pdf")
    for lab, r in ABL:                                   # où se trouve la variation : trait noir ou zones colorées ?
        s = {"trait": [], "couleur": []}
        for k in names:
            real = d.img(ABL[0][1], k, "real_B"); m = real.min(-1) < MASK_THR / 255; dk = real.max(-1) < DARK_THR
            for q, sel in (("trait", m & dk), ("couleur", m & ~dk)):
                if sel.any():
                    s[q].append(std(r, k)[sel].mean())
        print(f"   {lab} : écart-type moyen trait {np.mean(s['trait']):.1f}, zones colorées {np.mean(s['couleur']):.1f} (/255)")


def table(d, a):
    """Annexe : tous les runs à une graine, avec l'epoch réellement évaluée."""
    out = []
    names = [("edges2shoes tel quel", "baseline")] + [(f"Affiné, {NS[n]}", f"tuxemon_ft_{n}") for n in NS] \
        + [(f"De zéro, {NS[n]}", f"tuxemon_scratch_{n}") for n in NS] + [("\\quad L1 seule, 371", ABL[0][1]), ("\\quad cGAN seul, 371", ABL[1][1])]
    for t, r in names:
        ep = "--"
        if r != "baseline":
            o = dict(re.findall(r"^\s*(\w+): (\S+)", (a.data_root / f"checkpoints/{r}/train_opt.txt").read_text(), re.M))
            f = int(o["save_epoch_freq"])
            ep = (int(o["n_epochs"]) + int(o["n_epochs_decay"])) // f * f       # latest = dernier checkpoint périodique
        out.append(" & ".join([t, str(ep)] + [fr(d.v(r, m).mean(), k) for m, k in (("lpips", 3), ("ssim_mask", 3), ("psnr_mask", 1),
                              ("deltaE_mask", 1), ("edge_f1", 3), ("sat", 2))]) + " \\\\")
        if r in ("baseline", "tuxemon_ft_all"):
            out.append("\\addlinespace[2pt]")
    tex(a, "metrics_table.tex", out)


STEPS = {f.__name__: f for f in (examples, transfer, loss, interpret, patch, diversity, table)}


def main():
    ap = argparse.ArgumentParser()
    D = HOME / "DLA_projet/DLA_DATA"
    ap.add_argument("--data_root", type=Path, default=HOME / "DLA_DATA", help="checkpoints/ et results/ des anciens runs")
    ap.add_argument("--results", type=Path, nargs="+", default=[HOME / "DLA_DATA/results", HOME / "DLA_DATA_SEEDS/results"])
    ap.add_argument("--metrics", type=Path, default=D / "metrics", help="dossier de per_image.csv (compute_metrics.py --out)")
    ap.add_argument("--interp", type=Path, default=D / "interpretabilite")
    ap.add_argument("--div", type=Path, default=D / "diversite")
    ap.add_argument("--dataset", type=Path, default=Path("datasets/tuxemon"))
    ap.add_argument("--out", type=Path, default=Path("diapo/figures"))
    ap.add_argument("--show", nargs="+", default=["vivicinder-sheet", "furnursus-sheet", "abesnaki-sheet"])
    ap.add_argument("--creatures", nargs="+", default=["corvix", "vivitron", "velocitile"], help="exemples des slides sur G et D")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--only", nargs="+", choices=list(STEPS), default=list(STEPS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    setup()
    d = Data(a)
    for s in a.only:
        print(s)
        STEPS[s](d, a)


if __name__ == "__main__":
    main()
