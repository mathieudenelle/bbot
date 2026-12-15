"""
choix_env.py — choisit le module d'environnement de marche selon le run évalué.

Un run v14 contient env.txt (écrit par train_marche_v14.py) -> marche_env_v14 ; sinon marche_env.
Utilisé par eval_marche.py, voir_marche.py et piloter.py (lit --run dans la ligne de commande).
"""
import importlib
import os
import sys


def module_env(run):
    nom = "marche_env"
    try:
        with open(os.path.join(run, "env.txt"), encoding="utf-8") as f:
            nom = f.read().strip() or nom
    except OSError:
        pass
    return importlib.import_module(nom)


def module_depuis_argv(defaut_run="runs/marche_v12"):
    run, a = defaut_run, sys.argv
    for i, x in enumerate(a):
        if x == "--run" and i + 1 < len(a):
            run = a[i + 1]
        elif x.startswith("--run="):
            run = x.split("=", 1)[1]
    return module_env(run)
