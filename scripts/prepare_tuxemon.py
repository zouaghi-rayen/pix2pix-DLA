"""
Préparation du dataset Tuxemon pour pix2pix (contours -> sprite couleur).

À lancer EN LOCAL (le CRIANN n'a pas internet : HED doit télécharger ses poids).

Étapes pour chaque sprite :
  1. fond transparent -> fond blanc
  2. redimensionnement 256x256 en NEAREST (pixels nets)
  3. extraction des contours (HED via controlnet_aux, ou Canny en secours)
  4. inversion -> traits noirs sur fond blanc (comme edges2shoes)
  5. split train/test reproductible (seed)
  6. écriture des paires A|B (512x256) au format attendu par le repo
  7. grille d'aperçu + contrôles automatiques

Usage :
  pip install controlnet_aux opencv-python pillow numpy
  python scripts/prepare_tuxemon.py --src sprites/ --out datasets/tuxemon
  python scripts/prepare_tuxemon.py --src sprites/ --out datasets/tuxemon --pattern "*-front.png"
  python scripts/prepare_tuxemon.py --src sprites/ --out datasets/tuxemon --edges canny
  python scripts/prepare_tuxemon.py --src sprites/ --out datasets/tuxemon --pattern "*-sheet.png" --crop 0,0,64,64
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIZE = 256


def to_white_rgb(path: Path, crop=None) -> Image.Image:
    """(Découpe optionnelle,) fond transparent -> blanc, puis 256x256 sans flou."""
    im = Image.open(path).convert("RGBA")
    if crop:                                          # ex. vue de face d'une planche Tuxemon
        im = im.crop(crop)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    im = Image.alpha_composite(bg, im).convert("RGB")
    return im.resize((SIZE, SIZE), Image.NEAREST)


def edges_hed(detector, im: Image.Image, threshold: int | None) -> Image.Image:
    e = detector(im)                                  # traits blancs sur fond noir
    e = e.convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    e = ImageOps.invert(e)                            # -> traits noirs sur fond blanc
    if threshold is not None:                         # binarisation optionnelle (edges2shoes = contours binaires)
        e = e.point(lambda v: 0 if v < threshold else 255)
    return e.convert("RGB")


def edges_canny(im: Image.Image) -> Image.Image:
    import cv2
    g = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
    e = 255 - cv2.Canny(g, 100, 200)
    return Image.fromarray(e).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dossier des sprites PNG")
    ap.add_argument("--out", required=True, help="ex. datasets/tuxemon")
    ap.add_argument("--pattern", default="*.png", help='ex. "*-front.png" pour ne garder que les vues de face')
    ap.add_argument("--edges", choices=["hed", "lineart_anime", "canny"], default="hed")
    ap.add_argument("--threshold", type=int, default=None, help="binarise les contours HED (ex. 128)")
    ap.add_argument("--crop", type=lambda s: tuple(map(int, s.split(","))), default=None,
                    help='boîte x0,y0,x1,y1 à découper (planches Tuxemon : "0,0,64,64" = vue de face)')
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    files = sorted(src.rglob(args.pattern))
    if not files:
        raise SystemExit(f"Aucun fichier trouvé dans {src} avec {args.pattern}")

    detector = None
    if args.edges == "hed":
        from controlnet_aux import HEDdetector
        detector = HEDdetector.from_pretrained("lllyasviel/Annotators")
    elif args.edges == "lineart_anime":
        from controlnet_aux import LineartAnimeDetector
        detector = LineartAnimeDetector.from_pretrained("lllyasviel/Annotators")

    random.seed(args.seed)
    random.shuffle(files)
    n_test = max(1, int(len(files) * args.test_ratio))
    splits = {"test": files[:n_test], "train": files[n_test:]}

    empty = []
    for split, flist in splits.items():
        for sub in ("A", "B", "AB"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(flist):
            B = to_white_rgb(p, args.crop)
            if args.edges == "canny":
                A = edges_canny(B)
            else:
                A = edges_hed(detector, B, args.threshold if args.edges == "hed" else None)
                if args.edges == "lineart_anime":
                    A = ImageOps.invert(A.convert("L")).convert("RGB")

            # contrôle : contour quasi vide = problème (fond, seuil...)
            if np.array(A.convert("L")).mean() > 253:
                empty.append(p.name)

            name = f"{p.stem}.png"
            A.save(out / "A" / split / name)
            B.save(out / "B" / split / name)
            AB = Image.new("RGB", (2 * SIZE, SIZE))
            AB.paste(A, (0, 0)); AB.paste(B, (SIZE, 0))
            AB.save(out / "AB" / split / name)
            if i % 50 == 0:
                print(f"[{split}] {i}/{len(flist)}")

    # le repo attend datasets/tuxemon/{train,test}/ : on déplace AB/* à la racine
    for split in splits:
        dst = out / split
        dst.mkdir(exist_ok=True)
        for f in (out / "AB" / split).glob("*.png"):
            f.replace(dst / f.name)

    # grille d'aperçu : 12 paires
    sample = sorted((out / "train").glob("*.png"))[:12]
    if sample:
        grid = Image.new("RGB", (2 * SIZE * 3, SIZE * 4), "white")
        for k, f in enumerate(sample):
            grid.paste(Image.open(f), ((k % 3) * 2 * SIZE, (k // 3) * SIZE))
        grid.save(out / "preview.png")

    print(f"\nTrain : {len(splits['train'])} | Test : {len(splits['test'])}")
    print(f"Aperçu : {out / 'preview.png'}")
    if empty:
        print(f"ATTENTION : {len(empty)} contours quasi vides, à vérifier : {empty[:10]}")


if __name__ == "__main__":
    main()
