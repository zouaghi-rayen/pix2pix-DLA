"""
Crée un discriminateur PatchGAN initialisé aléatoirement (latest_net_D.pth).

Pourquoi : le modèle pré-entraîné edges2shoes ne fournit que G. Or --continue_train
recharge G ET D. On fine-tune donc G pré-entraîné avec un D neuf (D apprend à juger
des sprites, pas des chaussures).

À lancer depuis la racine du repo :
  python scripts/make_init_D.py --out checkpoints/init_D/latest_net_D.pth

⚠️ À VÉRIFIER contre la version du repo utilisée : signature de networks.define_D
et format des state_dict sauvegardés/rechargés (models/base_model.py : save_networks /
load_networks). Adapter si nécessaire.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import networks  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--input_nc", type=int, default=3)
ap.add_argument("--output_nc", type=int, default=3)
ap.add_argument("--ndf", type=int, default=64)
ap.add_argument("--n_layers_D", type=int, default=3)     # 3 couches = PatchGAN 70x70 (papier)
ap.add_argument("--norm", default="batch")
ap.add_argument("--init_type", default="normal")
ap.add_argument("--init_gain", type=float, default=0.02)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

torch.manual_seed(args.seed)
# D voit la paire (contour, sprite) concaténée -> input_nc + output_nc canaux
netD = networks.define_D(args.input_nc + args.output_nc, args.ndf, "basic",
                         args.n_layers_D, args.norm, args.init_type, args.init_gain)
# cette version du repo : define_D ne fait plus init_net -> on applique l'init du papier, N(0, 0.02)
networks.init_weights(netD, args.init_type, init_gain=args.init_gain)

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
torch.save(netD.cpu().state_dict(), out)
print(f"D initialisé sauvegardé : {out}")
