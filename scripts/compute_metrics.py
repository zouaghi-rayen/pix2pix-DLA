"""
Métriques des runs pix2pix Tuxemon (fake vs real_B), par image et résumées par (run, epoch).

Usage (depuis la racine du repo) :
  python scripts/compute_metrics.py --runs "tuxemon_ft_*"
  python scripts/compute_metrics.py --runs "tuxemon_scratch_*"      # ajoute au CSV, réutilise le cache
  python scripts/compute_metrics.py --runs "tuxemon_*" --max_images 5  # test rapide

Structure lue :
  <results_root>/*/<run>/test_<epoch>/images/<nom>_{real_A,fake_B,real_B}.png   (runs pix2pix)
  <results_root>/baseline/edges2shoes_pretrained/test_latest/images/<nom>_fake.png (baseline, modèle "test")
  vérité terrain de la baseline : --gt_dir (B) et le dossier A voisin.

Choix (à justifier dans le mémo) :
  - masque du monstre = pixels du VRAI sprite dont au moins un canal < MASK_THR/255 (fond blanc pur = 255) ;
  - histogrammes Lab : 64 bins, L sur [0, 100], a et b sur [-128, 127], cumulés sur tout le test set ;
  - contours : HED identique à prepare_tuxemon.py, binarisé à EDGE_THR ; real_A binarisé au même seuil ;
  - tolérance contours : dilatation par un disque de rayon EDGE_TOL px ;
  - meilleur checkpoint : LPIPS moyen minimal SUR LE TEST (optimiste : pas de jeu de validation).
Sorties : <out>/per_image.csv, <out>/summary.csv, cache par dossier dans <out>/cache/.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity
from skimage.morphology import disk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_tuxemon import edges_hed  # noqa: E402  même pipeline HED que la préparation

MASK_THR = 245
EDGE_THR = 128
EDGE_TOL = 2
LAB_BINS = 64
LAB_RANGES = [(0, 100), (-128, 127), (-128, 127)]
METRICS = ["l1", "l1_mask", "psnr", "psnr_mask", "ssim", "ssim_mask", "lpips", "deltaE_mask",
           "sat_fake_mask", "sat_real_mask", "edge_precision", "edge_recall", "edge_f1"]
KEYS = ["run", "init", "n_train", "epoch", "image"]
CACHE_VERSION = 1

_lpips = _hed = None


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def get_lpips():
    global _lpips
    if _lpips is None:
        import lpips
        _lpips = lpips.LPIPS(net="alex", verbose=False).eval()
    return _lpips


def get_hed():
    global _hed
    if _hed is None:
        from controlnet_aux import HEDdetector
        _hed = HEDdetector.from_pretrained("lllyasviel/Annotators")
    return _hed


def lpips_dist(f, r):
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() * 2 - 1
    with torch.no_grad():
        return get_lpips()(t(f), t(r)).item()


def psnr(f, r, m=None):
    mse = ((f - r) ** 2)[m].mean() if m is not None else ((f - r) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def saturation(x, m):
    mx, mn = x.max(-1), x.min(-1)
    return float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-8), 0)[m].mean())


def hed_edges(rgb):
    """Contours binaires (True = trait) d'une image RGB [0,1], pipeline de prepare_tuxemon.py."""
    im = Image.fromarray((rgb * 255).round().astype(np.uint8))
    return np.asarray(edges_hed(get_hed(), im, EDGE_THR).convert("L")) < EDGE_THR


def edge_prf(pred, gt):
    se = disk(EDGE_TOL)
    p = (pred & binary_dilation(gt, se)).sum() / max(pred.sum(), 1)
    r = (gt & binary_dilation(pred, se)).sum() / max(gt.sum(), 1)
    return float(p), float(r), float(2 * p * r / (p + r)) if p + r else 0.0


def lab_hist(lab_pixels):
    return [np.histogram(lab_pixels[:, c], bins=LAB_BINS, range=LAB_RANGES[c])[0].tolist() for c in range(3)]


def image_metrics(f, r, a):
    m = r.min(-1) < MASK_THR / 255
    if not m.any():
        m = np.ones(m.shape, bool)  # sprite entièrement blanc : on évite un masque vide
    s, smap = structural_similarity(f, r, channel_axis=-1, data_range=1.0, full=True)
    lf, lr = rgb2lab(f), rgb2lab(r)
    pe, re_, f1 = edge_prf(hed_edges(f), a < EDGE_THR / 255)
    row = dict(l1=np.abs(f - r).mean(), l1_mask=np.abs(f - r)[m].mean(), psnr=psnr(f, r), psnr_mask=psnr(f, r, m),
               ssim=s, ssim_mask=smap[m].mean(), lpips=lpips_dist(f, r),
               deltaE_mask=deltaE_ciede2000(lf, lr)[m].mean(),
               sat_fake_mask=saturation(f, m), sat_real_mask=saturation(r, m),
               edge_precision=pe, edge_recall=re_, edge_f1=f1)
    return {k: float(v) for k, v in row.items()}, lf[m], lr[m]


def self_check(gt_dir):
    """Identités attendues sur une vraie image : LPIPS(x,x)=0, SSIM(x,x)=1, ΔE(x,x)=0."""
    x = load(sorted(gt_dir.glob("*.png"))[0])
    assert lpips_dist(x, x) < 1e-6, "LPIPS(x,x) != 0"
    assert abs(structural_similarity(x, x, channel_axis=-1, data_range=1.0) - 1) < 1e-9, "SSIM(x,x) != 1"
    lab = rgb2lab(x)
    assert deltaE_ciede2000(lab, lab).max() < 1e-9, "ΔE(x,x) != 0"


def read_opt(path):
    if not path.exists():
        return {}
    return dict(re.findall(r"^\s*(\w+): (\S+)", path.read_text(), re.M))


def find_folders(args, n_all):
    """Liste de (run, init, n_train, epoch, dossier_images, motif_fake)."""
    out = []
    base = args.results_root / "baseline/edges2shoes_pretrained/test_latest/images"
    if base.exists():
        out.append(("baseline", "baseline", 0, 0, base, "_fake.png"))
    for d in sorted(args.results_root.glob(f"*/{args.runs}/test_*")):
        run = d.parent.name
        # tuxemon_<ft|scratch>_<N|all>[_<ablation>] ; ablation (L1, cGAN) -> init "scratch_L1", "scratch_cGAN"
        m = re.fullmatch(r"tuxemon_(ft|scratch)_(\d+|all)(?:_(\w+))?", run)
        if not m:
            print(f"  ! {run} ignoré : nom non reconnu")
            continue
        n_train = n_all if m[2] == "all" else int(m[2])
        init = ("pretrained" if m[1] == "ft" else "scratch") + (f"_{m[3]}" if m[3] else "")
        tag = d.name[len("test_"):]
        if tag == "latest":  # = dernière epoch ; ignorée si déjà testée sous son numéro
            opt = read_opt(args.checkpoints_dir / run / "train_opt.txt")
            if not opt:
                print(f"  ! {run}/test_latest ignoré : train_opt.txt introuvable")
                continue
            epoch = int(opt["epoch_count"]) - 1 + int(opt["n_epochs"]) + int(opt["n_epochs_decay"])
            if (d.parent / f"test_{epoch}").exists():
                continue
        else:
            epoch = int(tag)
        out.append((run, init, n_train, epoch, d / "images", "_fake_B.png"))
    return out


def process(folder, args, a_dir):
    run, init, n_train, epoch, img_dir, fake_suffix = folder
    cache = args.out / "cache" / f"{run}__{epoch}.json"
    if cache.exists() and not args.force:
        data = json.loads(cache.read_text())
        if data.get("version") == CACHE_VERSION:
            return data
    fakes = sorted(img_dir.glob(f"*{fake_suffix}"))[: args.max_images or None]
    rows, lab_f, lab_r = [], [], []
    for i, fp in enumerate(fakes):
        name = fp.name[: -len(fake_suffix)]
        rb, ra = img_dir / f"{name}_real_B.png", img_dir / f"{name}_real_A.png"
        r = load(rb if rb.exists() else args.gt_dir / f"{name}.png")
        a = load(ra if ra.exists() else a_dir / f"{name}.png").mean(-1)
        row, lf, lr = image_metrics(load(fp), r, a)
        rows.append(dict(run=run, init=init, n_train=n_train, epoch=epoch, image=name, **row))
        lab_f.append(lf); lab_r.append(lr)
        if i % 10 == 0:
            print(f"  {run} epoch {epoch} : {i}/{len(fakes)}", flush=True)
    data = dict(version=CACHE_VERSION, rows=rows,
                hist_fake=lab_hist(np.concatenate(lab_f)), hist_real=lab_hist(np.concatenate(lab_r)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def upper_bound(args, a_dir):
    """F1(real_A, HED(vrai sprite)) : plafond de cohérence des contours atteignable par le pipeline."""
    cache = args.out / "cache" / "upper_bound.json"
    if cache.exists() and not args.force:
        return json.loads(cache.read_text())
    rows = []
    for rp in sorted(args.gt_dir.glob("*.png"))[: args.max_images or None]:
        pe, re_, f1 = edge_prf(hed_edges(load(rp)), load(a_dir / rp.name).mean(-1) < EDGE_THR / 255)
        rows.append(dict(run="upper_bound", init="reference", n_train=0, epoch=0, image=rp.stem,
                         edge_precision=pe, edge_recall=re_, edge_f1=f1))
    data = dict(version=CACHE_VERSION, rows=rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def intersection(hf, hr):
    return [float(np.minimum(np.array(f) / max(sum(f), 1), np.array(r) / max(sum(r), 1)).sum()) for f, r in zip(hf, hr)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=Path, default=Path("results"))
    ap.add_argument("--gt_dir", type=Path, default=Path("datasets/tuxemon/B/test"))
    ap.add_argument("--checkpoints_dir", type=Path, default=Path("checkpoints"))
    ap.add_argument("--out", type=Path, default=Path("metrics"))
    ap.add_argument("--runs", default="tuxemon_*", help='motif des runs, ex. "tuxemon_ft_*"')
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="ignore le cache")
    args = ap.parse_args()

    if args.max_images:  # essais rapides : sorties à part, pour ne jamais écraser les vrais CSV
        args.out = args.out / f"_test_n{args.max_images}"
    a_dir = args.gt_dir.parents[1] / "A" / args.gt_dir.name
    n_all = len(list((args.gt_dir.parents[1] / "train").glob("*.png")))
    self_check(args.gt_dir)

    folders = find_folders(args, n_all)
    print(f"{len(folders)} dossiers à évaluer")
    datasets = [process(f, args, a_dir) for f in folders] + [upper_bound(args, a_dir)]

    # on garde les lignes déjà présentes pour les runs non concernés par --runs (ex. ft puis scratch)
    args.out.mkdir(parents=True, exist_ok=True)
    per_image = args.out / "per_image.csv"
    new_rows = [r for d in datasets for r in d["rows"]]
    done = {(r["run"], str(r["epoch"])) for r in new_rows}
    old_rows = []
    if per_image.exists():
        with open(per_image) as fh:
            old_rows = [r for r in csv.DictReader(fh) if (r["run"], r["epoch"]) not in done]
    with open(per_image, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=KEYS + METRICS, restval="")
        w.writeheader(); w.writerows(old_rows + new_rows)

    # résumé : recalculé à partir de per_image.csv + histogrammes du cache
    with open(per_image) as fh:
        rows = list(csv.DictReader(fh))
    hists = {}
    for c in (args.out / "cache").glob("*.json"):
        d = json.loads(c.read_text())
        if "hist_fake" in d and d["rows"]:
            hists[(d["rows"][0]["run"], str(d["rows"][0]["epoch"]))] = intersection(d["hist_fake"], d["hist_real"])
    groups = {}
    for r in rows:
        groups.setdefault((r["run"], r["epoch"]), []).append(r)
    summary = []
    for (run, epoch), rs in groups.items():
        s = dict(run=run, init=rs[0]["init"], n_train=rs[0]["n_train"], epoch=epoch, n_images=len(rs))
        for m in METRICS:
            v = np.array([float(r[m]) for r in rs if r[m] != ""])
            s[f"{m}_mean"] = f"{v.mean():.4f}" if v.size else ""
            s[f"{m}_std"] = f"{v.std():.4f}" if v.size else ""
        for c, val in zip("Lab", hists.get((run, epoch), ["", "", ""])):
            s[f"lab_inter_{c}"] = f"{val:.4f}" if val != "" else ""
        summary.append(s)
    # meilleur checkpoint par run : LPIPS moyen minimal sur le test (optimiste, pas de validation)
    for run in {s["run"] for s in summary if s["init"] not in ("baseline", "reference")}:
        best = min((s for s in summary if s["run"] == run), key=lambda s: float(s["lpips_mean"]))
        best["best_lpips"] = 1
    summary.sort(key=lambda s: (s["run"], int(s["epoch"])))
    cols = ["run", "init", "n_train", "epoch", "n_images", "best_lpips"] + \
           [f"{m}_{x}" for m in METRICS for x in ("mean", "std")] + ["lab_inter_L", "lab_inter_a", "lab_inter_b"]
    with open(args.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader(); w.writerows(summary)
    print(f"Écrit : {per_image} ({len(rows)} lignes), {args.out / 'summary.csv'} ({len(summary)} lignes)")


if __name__ == "__main__":
    main()
