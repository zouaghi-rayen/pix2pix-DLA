"""
Lance train.py ou test.py, sans les modifier, après avoir fixé les graines aléatoires.

Usage : python scripts/run_seeded.py <seed> <train.py|test.py> [options habituelles du script]
Ex.   : python scripts/run_seeded.py 42 train.py --dataroot ./datasets/tuxemon --name essai --model pix2pix

Fixe random, NumPy et PyTorch (CPU et CUDA) avant la création du DataLoader et des réseaux. Les workers du
DataLoader dérivent leur graine de PyTorch : ordre des images, miroir, poids initiaux et dropout sont donc fixés.

Limites, à même graine :
  - cudnn.benchmark reste actif comme dans les runs précédents (models/base_model.py) : pas de garantie au bit près ;
  - si l'architecture de D change, G initial est le même, mais pas l'ordre des images, le miroir ni le dropout
    (construire D consomme des nombres aléatoires avant le DataLoader et l'entraînement).
L'empreinte des poids initiaux de G et D est affichée à l'entraînement, pour le vérifier dans les logs.
"""
import hashlib
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

seed, script = int(sys.argv[1]), sys.argv[2]
root = Path(__file__).resolve().parents[1]

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)  # CPU et tous les GPU
print(f"Graine {seed} fixée pour {script} (random, numpy, torch CPU + CUDA)", flush=True)

sys.path.insert(0, str(root))          # comme si le script était lancé depuis la racine du repo
sys.argv = [script] + sys.argv[3:]

if script == "train.py":  # affichage seul : init_net est appelé tel quel, aucun nombre aléatoire consommé
    from models import networks
    init_net = networks.init_net

    def init_net_log(net, *args, **kwargs):
        net = init_net(net, *args, **kwargs)
        h = hashlib.md5(b"".join(v.cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
        print(f"Poids initiaux {type(net).__name__} : {h}", flush=True)
        return net

    networks.init_net = init_net_log

runpy.run_path(str(root / script), run_name="__main__")
