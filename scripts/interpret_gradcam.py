"""
Interprétabilité du pix2pix Tuxemon : par où passent la forme et la couleur, et que regarde D ?

1. Coupures dans G (test causal). À chaque étage du U-Net, on remplace la connexion directe par sa
   moyenne sur le jeu de test, et on mesure ce qui change sur le monstre : luminosité (|dL|) ou
   couleur (distance dans le plan ab), dans l'espace CIELAB.
2. Grad-CAM sur G. Sortie étudiée : chroma moyenne du monstre. Deux variantes :
     "gradcam"    : poids = gradient moyenné sur l'espace (méthode d'origine, conçue pour un classifieur) ;
     "hirescam"   : gradient x activation, position par position (pas de moyenne spatiale).
3. Grad-CAM sur D. Sortie étudiée : score moyen du PatchGAN. Pour une image générée, la carte montre
   ce qui la fait juger fausse.
4. Indices utilisés par D : score d'un vrai sprite dont on affaiblit les couleurs ou change la teinte.

Test de fidélité (2 et 3) : on efface dans la couche les 25 % de cases du monstre les plus fortes de la
carte, et on compare à 25 % de cases tirées au hasard. Une carte utile doit faire mieux que le hasard.

G et D restent en mode train, comme dans test.py (dropout actif, batchnorm sur l'image), seed fixée.
Aucun fichier du dépôt n'est modifié : les mesures passent par des hooks PyTorch.

Usage (depuis la racine du repo, CPU suffisant) :
  python scripts/interpret_gradcam.py --data_root ~/DLA_DATA --out ~/DLA_projet/DLA_DATA/interpretabilite
  python scripts/interpret_gradcam.py --data_root ~/DLA_DATA --out /tmp/essai --max_images 3   # essai rapide
  python scripts/interpret_gradcam.py --data_root ~/DLA_DATA --out ... --figures_only          # figures seules
Lit : <data_root>/checkpoints/<run>/latest_net_{G,D}.pth et les paires <nom>_real_{A,B}.png d'un run.
Dépendances : torch, numpy, pillow, scipy, scikit-image, matplotlib.
"""
import argparse
import csv
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import wilcoxon
from skimage.color import lab2rgb, rgb2lab

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import networks  # noqa: E402

MASK_THR = 245 / 255   # monstre = au moins un canal sous ce seuil (comme compute_metrics.py)
DARK_THR = 30 / 255    # en dessous : trait noir, sans couleur définie
TOP = 0.25             # part des cases du monstre effacées dans le test de fidélité
HUES = (60, 120, 180, 240, 300)
RUNS = ["tuxemon_scratch_all", "tuxemon_scratch_all_L1", "tuxemon_scratch_all_cGAN", "tuxemon_ft_all"]
LABEL = {"tuxemon_scratch_all": "L1 + cGAN", "tuxemon_scratch_all_L1": "L1 seule",
         "tuxemon_scratch_all_cGAN": "cGAN seul", "tuxemon_ft_all": "fine-tuning"}
G_LEVELS = {4: 16, 5: 8}   # profondeur du bloc U-Net -> résolution de la carte
D_LAYER = 10               # sortie de la dernière couche cachée de D (512 canaux, 31x31)


# ------------------------------------------------------------------ données et couleurs
def load(p):
    x = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
    return torch.from_numpy(x).permute(2, 0, 1)[None]


def to_np(x):
    return x[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy().astype(float)


def lab_t(x):
    """RGB [0,1] -> CIELAB, version dérivable de skimage.color.rgb2lab."""
    x = x.clamp(0, 1)
    lin = torch.where(x > 0.04045, ((x + 0.055) / 1.055).clamp_min(1e-8) ** 2.4, x / 12.92)
    m = x.new_tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
    z = torch.einsum("ij,bjhw->bihw", m / x.new_tensor([[0.95047], [1.0], [1.08883]]), lin)
    f = torch.where(z > 0.008856, z.clamp_min(1e-8) ** (1 / 3), 7.787 * z + 16 / 116)
    return torch.cat([116 * f[:, 1:2] - 16, 500 * (f[:, :1] - f[:, 1:2]), 200 * (f[:, 1:2] - f[:, 2:3])], 1)


def chroma(y):
    return (lab_t(y)[:, 1:].pow(2).sum(1, keepdim=True) + 1e-4).sqrt()


def monster(y):
    return y.amin(1, keepdim=True) < MASK_THR


def colored(y):
    return monster(y) & (y.amax(1, keepdim=True) >= DARK_THR)


def recolor(y, sat=1.0, hue=0.0):
    """Sprite avec chroma x sat et teinte tournée de hue degrés (luminosité conservée)."""
    lab = rgb2lab(to_np(y))
    a, b, t = lab[..., 1].copy(), lab[..., 2].copy(), np.deg2rad(hue)
    lab[..., 1], lab[..., 2] = sat * (a * np.cos(t) - b * np.sin(t)), sat * (a * np.sin(t) + b * np.cos(t))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # couleurs hors gamut : rognées par skimage
        return torch.from_numpy(lab2rgb(lab).astype(np.float32)).permute(2, 0, 1)[None].to(y)


# ------------------------------------------------------------------ U-Net instrumenté
class Probe:
    """G avec un hook par étage : lit, remplace ou rend dérivable la sortie [connexion directe | chemin profond]."""

    def __init__(self, path, device):
        self.G = networks.define_G(3, 3, 64, "unet_256", "batch", True)
        self.G.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.G.to(device).train()
        for p in self.G.parameters():
            p.requires_grad_(False)
        self.out, self.edit, self.want_grad = {}, {}, None
        block, depth = self.G.model.model[1], 1
        while block is not None:                       # étage 1 = 128 px ... étage 7 = 2 px
            block.register_forward_hook(self._hook(depth))
            block = next((c for c in block.model if isinstance(c, networks.UnetSkipConnectionBlock)), None)
            depth += 1
        self.depths = range(1, depth)

    def _hook(self, i):
        def h(module, inputs, o):
            if i in self.edit:
                o = self.edit[i](o)
            if i == self.want_grad:
                o = o.detach().requires_grad_(True)
            self.out[i] = o
            return o.clone()                           # la ReLU suivante du repo est en place
        return h

    def __call__(self, x):
        torch.manual_seed(0)                           # même dropout pour toutes les variantes
        return (self.G(x) + 1) / 2


def means_per_level(g, X):
    acc = {}
    with torch.no_grad():
        for x in X:
            g(x)
            for i, o in g.out.items():
                acc[i] = acc.get(i, 0) + o / len(X)
    return acc


def cut(mean, half):
    """Remplace une moitié des canaux (connexion directe ou chemin profond) par sa moyenne sur le test."""
    c = mean.shape[1] // 2
    s = {"skip": slice(0, c), "deep": slice(c, None), "both": slice(None)}[half]

    def f(o):
        o = o.clone()
        o[:, s] = mean[:, s]
        return o
    return f


def cut_table(g, means):
    """Nom de coupure -> modifications. '1px' = goulot ; '<=Npx' = tout ce qui passe par N px et moins."""
    t = {f"{256 >> i}px": {i: cut(means[i], "skip")} for i in g.depths}
    last = max(g.depths)
    t["1px"] = {last: cut(means[last], "deep")}
    t["<=16px"], t["<=8px"] = {4: cut(means[4], "both")}, {5: cut(means[5], "both")}
    return t


# ------------------------------------------------------------------ Grad-CAM et test de fidélité
def cams(A, grad):
    return {"gradcam": F.relu((grad.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True)),
            "hirescam": F.relu((grad * A).sum(1, keepdim=True))}


def cells(y, size):
    return (F.adaptive_avg_pool2d(monster(y).float(), size) > 0.25).flatten().nonzero().flatten()


def fidelity(cam, idx, drop, rng):
    """Baisse de la sortie quand on efface les cases fortes de la carte, contre des cases au hasard."""
    k = max(1, round(TOP * len(idx)))
    order = idx[cam.flatten()[idx].argsort(descending=True)]
    rand = [idx[torch.tensor(rng.permutation(len(idx))[:k], device=idx.device)] for _ in range(3)]
    inside = cam.flatten()[idx].sum() / cam.sum().clamp_min(1e-12)
    return dict(drop_top=drop(order[:k]), drop_random=float(np.mean([drop(r) for r in rand])),
                cam_in_monster=inside.item(), monster_area=len(idx) / cam.numel())


def erase(A, mean, sel):
    m = torch.zeros(A.shape[2] * A.shape[3], device=A.device)
    m[sel] = 1
    m = m.view(1, 1, *A.shape[2:])
    return A * (1 - m) + mean * m


def cam_G(g, x, y, depth):
    g.want_grad = depth
    t = chroma(g(x))[colored(y)].mean()
    A = g.out[depth]
    grad, = torch.autograd.grad(t, A)
    g.want_grad = None
    return t.item(), A.detach(), cams(A.detach(), grad)


def load_D(path, device):
    D = networks.define_D(6, 64, "basic", 3, "batch")
    D.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    D.to(device).train()
    for p in D.parameters():
        p.requires_grad_(False)
    return D


def pair(x, img):
    return torch.cat([x, img * 2 - 1], 1)


def cam_D(D, x, img, sign):
    """sign=-1 : ce qui pousse D à dire 'faux' ; +1 : ce qui le pousse à dire 'vrai'."""
    A = D.model[:D_LAYER + 1](pair(x, img)).detach().requires_grad_(True)
    tail = lambda a: sign * D.model[D_LAYER + 1:](a).mean()
    s = tail(A.clone())
    grad, = torch.autograd.grad(s, A)
    return s.item(), A.detach(), cams(A.detach(), grad), tail


# ------------------------------------------------------------------ calculs
def analyse(args, names, X, Y):
    ckpt, rng = args.data_root / "checkpoints", np.random.default_rng(0)
    cuts, fid, cues = [], [], []
    for run in args.runs:
        print(f"{run} : G", flush=True)
        g = Probe(ckpt / run / "latest_net_G.pth", args.device)
        means = means_per_level(g, X)
        fakes = []
        for n, x, y in zip(names, X, Y):
            m = monster(y)
            with torch.no_grad():
                base = g(x)
                # mêmes 8 bits que les PNG des vrais sprites : D ne peut pas s'aider de la quantification
                fakes.append((base.clamp(0, 1) * 255).round() / 255)
                for c, edit in cut_table(g, means).items():
                    g.edit = edit
                    d = lab_t(g(x)) - lab_t(base)
                    cuts.append(dict(run=run, image=n, coupure=c, dL=d[:, :1].abs()[m].mean().item(),
                                     dab=d[:, 1:].norm(dim=1, keepdim=True)[m].mean().item()))
                g.edit = {}
            if colored(y).sum() < 50:
                continue
            for depth, px in G_LEVELS.items():
                t, A, maps = cam_G(g, x, y, depth)
                mu = means[depth].mean((2, 3), keepdim=True)

                def drop(sel):
                    g.edit = {depth: lambda o: erase(o, mu, sel)}
                    with torch.no_grad():
                        r = chroma(g(x))[colored(y)].mean().item()
                    g.edit = {}
                    return t - r
                for v, cam in maps.items():
                    fid.append(dict(run=run, reseau="G", couche=f"{px}px", entree="contour", variante=v, image=n,
                                    **fidelity(cam, cells(y, A.shape[2:]), drop, rng)))
        if run.endswith("_L1"):
            continue                                   # D n'a pas influencé G dans ce run
        print(f"{run} : D", flush=True)
        D = load_D(ckpt / run / "latest_net_D.pth", args.device)
        for kind, imgs, sign in (("genere", fakes, -1), ("vrai", Y, 1)):
            with torch.no_grad():
                mu = sum(D.model[:D_LAYER + 1](pair(x, i)).mean((2, 3), keepdim=True) for x, i in zip(X, imgs)) / len(X)
            for n, x, y, img in zip(names, X, Y, imgs):
                s, A, maps, tail = cam_D(D, x, img, sign)

                def drop(sel):
                    with torch.no_grad():
                        return s - tail(erase(A, mu, sel)).item()
                for v, cam in maps.items():
                    fid.append(dict(run=run, reseau="D", couche="31px", entree=kind, variante=v, image=n,
                                    **fidelity(cam, cells(y, A.shape[2:]), drop, rng)))
        with torch.no_grad():
            score = lambda x, img: D(pair(x, img)).mean().item()
            for k, (n, x, y) in enumerate(zip(names, X, Y)):
                v = {"vrai sprite": score(x, y), "couleurs x0,5": score(x, recolor(y, sat=0.5)),
                     "teinte changee": float(np.mean([score(x, recolor(y, hue=h)) for h in HUES])),
                     "autre monstre": score(x, Y[(k + 1) % len(Y)]), "genere": score(x, fakes[k])}
                cues += [dict(run=run, image=n, entree=e, score_D=s) for e, s in v.items()]
    for name, rows in (("coupures", cuts), ("fidelite", fid), ("indices_D", cues)):
        with open(args.out / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


# ------------------------------------------------------------------ résumé
def read(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def col(rows, key, **sel):
    return np.array([float(r[key]) for r in rows if all(r[k] == v for k, v in sel.items())])


def pval(a, b, alternative="two-sided"):
    return wilcoxon(a, b, alternative=alternative).pvalue if np.any(a != b) else 1.0


def summary(args):
    cuts, fid, cues = (read(args.out / f"{n}.csv") for n in ("coupures", "fidelite", "indices_D"))
    out = ["COUPURES dans G : changement moyen sur le monstre (unités CIELAB), p = Wilcoxon luminosité vs couleur"]
    for run in args.runs:
        out.append(f"  {run}")
        for c in dict.fromkeys(r["coupure"] for r in cuts):
            a, b = col(cuts, "dL", run=run, coupure=c), col(cuts, "dab", run=run, coupure=c)
            out.append(f"    {c:>7s}  luminosité {a.mean():5.1f}  couleur {b.mean():5.1f}  p={pval(a, b):.1e}")
    out.append("FIDÉLITÉ : baisse de la sortie, 25 % de cases les plus fortes vs au hasard (p unilatéral)")
    for key in dict.fromkeys((r["run"], r["reseau"], r["couche"], r["entree"], r["variante"]) for r in fid):
        sel = dict(zip(("run", "reseau", "couche", "entree", "variante"), key))
        t, r = col(fid, "drop_top", **sel), col(fid, "drop_random", **sel)
        out.append(f"  {' '.join(key):62s} top {t.mean():6.2f}  hasard {r.mean():6.2f}  p={pval(t, r, 'greater'):.1e}  "
                   f"carte dans le monstre {col(fid, 'cam_in_monster', **sel).mean():.2f} "
                   f"(aire {col(fid, 'monster_area', **sel).mean():.2f})")
    out.append("INDICES de D : score moyen (logit, > 0 = jugé vrai), p vs vrai sprite")
    for run in dict.fromkeys(r["run"] for r in cues):
        ref = col(cues, "score_D", run=run, entree="vrai sprite")
        for e in dict.fromkeys(r["entree"] for r in cues):
            v = col(cues, "score_D", run=run, entree=e)
            out.append(f"  {run:26s} {e:15s} {v.mean():6.2f}  p={pval(v, ref):.1e}")
        a, b = col(cues, "score_D", run=run, entree="couleurs x0,5"), col(cues, "score_D", run=run, entree="teinte changee")
        out.append(f"  {run:26s} couleurs x0,5 vs teinte changée : p={pval(a, b):.1e}")
    (args.out / "resume.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


# ------------------------------------------------------------------ figures
BLUE, ORANGE, INK, MUTED, GRID = "#2a7be4", "#f47430", "#1f2328", "#5c6670", "#e6e6e3"
LEVELS = ["128px", "64px", "32px", "16px", "8px", "4px", "2px", "1px"]


def ci(v):
    return 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b8bcc0")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_cuts(ax, rows, run, fs, legend=True):
    for key, c, lab, mk in (("dL", BLUE, "luminosité (trait, ombres)", "o"), ("dab", ORANGE, "couleur", "s")):
        v = [col(rows, key, run=run, coupure=l) for l in LEVELS]
        ax.errorbar(range(len(LEVELS)), [x.mean() for x in v], yerr=[ci(x) for x in v], color=c, marker=mk,
                    ms=fs * 0.65, lw=2, elinewidth=1, label=lab)
    style(ax)
    ax.set_xticks(range(len(LEVELS)), [l[:-2] for l in LEVELS], fontsize=fs)
    ax.tick_params(axis="y", labelsize=fs)
    top = max(col(rows, k, run=run, coupure=l).mean() for k in ("dL", "dab") for l in LEVELS)
    ax.set_ylim(0, max(1.8 * top, ax.get_ylim()[1]))   # place pour la légende
    ax.set_xlabel("connexion coupée (px ; 1 = goulot)", fontsize=fs, color=INK)
    ax.set_ylabel("changement (CIELAB)", fontsize=fs, color=INK)
    if legend:
        ax.legend(fontsize=fs, frameon=False, loc="upper right")


def plot_cues(ax, rows, run, fs):
    items = [("vrai sprite", "vrai sprite"), ("teinte changee", "teinte changée"), ("couleurs x0,5", "couleurs ternies"),
             ("autre monstre", "autre monstre"), ("genere", "image générée")]
    v = [col(rows, "score_D", run=run, entree=k) for k, _ in items]
    ax.errorbar([x.mean() for x in v], range(len(v)), xerr=[ci(x) for x in v], fmt="o", color=BLUE, ms=fs * 0.75, elinewidth=1.5)
    for i, x in enumerate(v):
        ax.annotate(f"{x.mean():.1f}".replace(".", ","), (x.mean(), i), xytext=(0, fs * 0.6), textcoords="offset points",
                    ha="center", fontsize=fs, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    style(ax, "x")
    ax.set_yticks(range(len(v)), [t for _, t in items], fontsize=fs)
    ax.set_ylim(len(v) - 0.6, -0.7)
    ax.tick_params(axis="x", labelsize=fs)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("score de D (< 0 : jugé faux)", fontsize=fs, color=INK)


def overlay(img, cam):
    """Carte normalisée par image, une seule teinte : blanc = rien, orange foncé = fort."""
    import matplotlib
    c = F.interpolate(cam, size=256, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    c = c / max(c.max(), 1e-12)
    g = np.repeat(to_np(img).mean(-1, keepdims=True), 3, -1) * 0.45 + 0.55
    heat = matplotlib.colormaps["Oranges"](0.25 + 0.75 * c)[..., :3]
    a = np.clip(c * 1.3, 0, 0.92)[..., None]
    return np.clip(g * (1 - a) + heat * a, 0, 1)


def patch_map(D, x, img, vmax=12):
    """Les 30x30 décisions du PatchGAN (un score par patch de 70x70 px) : orange = faux, bleu = vrai, blanc = 0."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("faux_vrai", ["#a63c06", ORANGE, "#f7f7f5", BLUE, "#0f3f86"])
    with torch.no_grad():
        s = D(pair(x, img))
    s = F.interpolate(s, size=256, mode="nearest")[0, 0].cpu().numpy()
    return cmap(np.clip(s / (2 * vmax) + 0.5, 0, 1))[..., :3]


def figure_D(args, names, X, Y, run):
    """Image générée et vrai sprite vus par D : décisions par patch, puis Grad-CAM."""
    g = Probe(args.data_root / "checkpoints" / run / "latest_net_G.pth", args.device)
    D = load_D(args.data_root / "checkpoints" / run / "latest_net_D.pth", args.device)
    P = {}
    for n in args.show:
        x, y = X[names.index(n)], Y[names.index(n)]
        with torch.no_grad():
            fake = (g(x).clamp(0, 1) * 255).round() / 255
        P[n] = {"contour": to_np((x + 1) / 2), "faux": to_np(fake), "vrai": to_np(y),
                "patch faux": patch_map(D, x, fake), "patch vrai": patch_map(D, x, y),
                "cam faux": overlay(fake, cam_D(D, x, fake, -1)[2]["gradcam"]),
                "cam vrai": overlay(y, cam_D(D, x, y, 1)[2]["gradcam"])}
    return P


def panels(args, names, X, Y, run):
    """Images des figures pour un modèle : {monstre: {colonne: image}}."""
    g = Probe(args.data_root / "checkpoints" / run / "latest_net_G.pth", args.device)
    D = load_D(args.data_root / "checkpoints" / run / "latest_net_D.pth", args.device)
    table, out = cut_table(g, means_per_level(g, X)), {}
    for n in args.show:
        k = names.index(n)
        x, y = X[k], Y[k]
        with torch.no_grad():
            fake = g(x).clamp(0, 1)
            p = {"contour": to_np((x + 1) / 2), "généré": to_np(fake), "vrai sprite": to_np(y)}
            for c in ("32px", "<=16px"):
                g.edit = table[c]
                p[c] = to_np(g(x))
            g.edit = {}
        for depth, px in G_LEVELS.items():
            _, _, maps = cam_G(g, x, y, depth)
            p[f"G {px} gradcam"], p[f"G {px} hirescam"] = (overlay(fake, maps[v]) for v in ("gradcam", "hirescam"))
        p["D faux"] = overlay(fake, cam_D(D, x, (fake * 255).round() / 255, -1)[2]["gradcam"])
        out[n] = p
    return out


def image_grid(fig, spec, P, cols, fs):
    sub = spec.subgridspec(len(P), len(cols), wspace=0.05, hspace=0.05)
    for i, (n, p) in enumerate(P.items()):
        for j, (key, title) in enumerate(cols):
            ax = fig.add_subplot(sub[i, j])
            ax.imshow(p[key], interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#c9ccd0")
            if i == 0:
                ax.set_title(title, fontsize=fs, color=INK, pad=4)
            if j == 0:
                ax.set_ylabel(n.replace("-sheet", ""), fontsize=fs, color=INK)


def figures(args, names, X, Y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cuts, cues = read(args.out / "coupures.csv"), read(args.out / "indices_D.csv")
    main = args.runs[0]
    P = panels(args, names, X, Y, main)

    def save(fig, name):
        fig.savefig(args.out / name, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("  ", args.out / name)

    cols = [("contour", "contour"), ("généré", "généré"), ("32px", "sans la\nconnexion 32"),
            ("<=16px", "sans les\nétages ≤ 16"), ("D faux", "Grad-CAM D\n(« faux »)"), ("vrai sprite", "vrai sprite")]
    # mémo : pleine largeur (figure*)
    fig = plt.figure(figsize=(7.2, 4.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.3)
    image_grid(fig, gs[0], dict(list(P.items())[:2]), cols, 7.5)
    low = gs[1].subgridspec(1, 2, wspace=0.62, width_ratios=[1.25, 1])
    plot_cuts(fig.add_subplot(low[0]), cuts, main, 7.5)
    plot_cues(fig.add_subplot(low[1]), cues, main, 7.5)
    save(fig, "fig6_interpretabilite_memo.png")

    # slides : 16/9, trois monstres et un seul graphique
    fig = plt.figure(figsize=(13.3, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.5, 1], wspace=0.33)
    image_grid(fig, gs[0], P, cols, 11)
    right = gs[1].subgridspec(2, 1, hspace=0.5)
    plot_cuts(fig.add_subplot(right[0]), cuts, main, 10.5)
    plot_cues(fig.add_subplot(right[1]), cues, main, 10.5)
    save(fig, "fig6_interpretabilite_slides.png")

    # annexe : cartes Grad-CAM de G, méthode d'origine et variante
    fig = plt.figure(figsize=(9, 5.6))
    image_grid(fig, fig.add_gridspec(1, 1)[0], P, [("généré", "généré"), ("G 8 gradcam", "Grad-CAM\n8 px"),
               ("G 8 hirescam", "gradient × act.\n8 px"), ("G 16 gradcam", "Grad-CAM\n16 px"),
               ("G 16 hirescam", "gradient × act.\n16 px")], 10)
    save(fig, "annexe_gradcam_G.png")

    # annexe : ce que voit D, sur l'image générée et sur le vrai sprite
    fig = plt.figure(figsize=(12, 5.5))
    image_grid(fig, fig.add_gridspec(1, 1)[0], figure_D(args, names, X, Y, main),
               [("contour", "contour"), ("faux", "image générée"), ("patch faux", "décision de D\npar patch"),
                ("cam faux", "Grad-CAM :\npourquoi « faux »"), ("vrai", "vrai sprite"),
                ("patch vrai", "décision de D\npar patch"), ("cam vrai", "Grad-CAM :\npourquoi « vrai »")], 11)
    save(fig, "gradcam_D.png")

    # annexe : mêmes coupures pour tous les modèles
    fig, axes = plt.subplots(1, len(args.runs), figsize=(3.6 * len(args.runs), 3.2), sharey=True, squeeze=False)
    for i, (ax, run) in enumerate(zip(axes[0], args.runs)):
        plot_cuts(ax, cuts, run, 9, legend=i == 0)
        ax.set_title(LABEL.get(run, run), fontsize=11, color=INK)
        if i:
            ax.set_ylabel("")
    fig.tight_layout()
    save(fig, "annexe_coupures_modeles.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=Path, required=True, help="dossier contenant checkpoints/ et results/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS, help="le premier est celui des figures principales")
    ap.add_argument("--show", nargs="+", default=["vivicinder-sheet", "furnursus-sheet", "abesnaki-sheet"])
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--figures_only", action="store_true", help="réutilise les CSV déjà calculés")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.data_root, args.out = args.data_root.expanduser(), args.out.expanduser()
    args.out.mkdir(parents=True, exist_ok=True)

    src = next(iter(sorted(args.data_root.glob(f"results/*/{args.runs[0]}/test_*/images"))))
    files = sorted(src.glob("*_real_A.png"))
    if args.max_images:
        files = [f for f in files if f.name[:-len("_real_A.png")] in args.show] + files
        files = list(dict.fromkeys(files))[: max(args.max_images, len(args.show))]
    names = [f.name[: -len("_real_A.png")] for f in files]
    X = [load(f).to(args.device) * 2 - 1 for f in files]
    Y = [load(str(f).replace("_real_A", "_real_B")).to(args.device) for f in files]
    print(f"{len(files)} images de test, {args.device}")

    if not args.figures_only:
        analyse(args, names, X, Y)
    summary(args)
    figures(args, names, X, Y)


if __name__ == "__main__":
    main()
