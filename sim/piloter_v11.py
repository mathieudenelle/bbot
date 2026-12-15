"""
piloter_v11.py — piloter / regarder la politique marche_v11 (47 observations) avec SON environnement
d'origine (marche_env_v7.bak.py), alors que marche_env.py est passé en v12 (48 observations).

Mêmes touches que piloter.py (flèches, Page préc./suiv., Entrée = stop, Suppr = remettre debout,
Fin = recharger le dernier checkpoint, Inser = randomisation + poussées).

Usage (depuis sim/) :
  python piloter_v11.py                 # meilleur modèle de runs/marche_v11
  python piloter_v11.py --dernier       # dernier checkpoint
"""
import importlib.util
import os
import runpy
import sys

ici = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("marche_env", os.path.join(ici, "marche_env_v7.bak.py"))
module = importlib.util.module_from_spec(spec)
sys.modules["marche_env"] = module          # piloter.py et voir_marche.py utiliseront l'environnement de v11
spec.loader.exec_module(module)

if "--run" not in sys.argv:
    sys.argv += ["--run", os.path.join("runs", "marche_v11")]
runpy.run_path(os.path.join(ici, "piloter.py"), run_name="__main__")
