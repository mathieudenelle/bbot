#!/usr/bin/env bash
# installer.sh — prépare le serveur d'entraînement (Ubuntu Server, sans écran) pour Bbot.
# À lancer depuis la racine du dépôt :   bash serveur/installer.sh
# Crée .venv/ à la racine du dépôt, installe PyTorch CPU + MuJoCo + stable-baselines3, puis vérifie l'environnement.
set -euo pipefail
cd "$(dirname "$0")/.."

sudo apt-get update -q
sudo apt-get install -y -q python3-venv python3-pip git tmux htop

PY=${PY:-python3}
if ! $PY -m venv .venv 2>/dev/null; then
    echo "python3 -m venv a échoué : installe python3-venv, ou utilise uv (voir serveur/README.md)"; exit 1
fi
source .venv/bin/activate
pip install -q --upgrade pip
# PyTorch CPU seulement (pas de GPU sur le serveur pour l'instant) : roue beaucoup plus légère
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q "mujoco>=3.3" "gymnasium>=1.0" "stable-baselines3>=2.4" numpy tensorboard

cd sim
python - <<'EOF'
import os, time, numpy as np
import mujoco, torch, stable_baselines3 as sb3
print(f"mujoco {mujoco.__version__}  torch {torch.__version__}  sb3 {sb3.__version__}  coeurs {os.cpu_count()}")
import getup_env_v2 as E
env = E.RelevageEnv(dr=True, pas_total=10**9)
env.reset(seed=0)
t0, n = time.perf_counter(), 0
while n < 1000:
    _, _, _, tr, _ = env.step(np.random.uniform(-1, 1, 10)); n += 1
    if tr: env.reset()
print(f"environnement relevage v2 OK : {n / (time.perf_counter() - t0):.0f} pas/s sur un coeur")
EOF
echo "Installation terminée. Lancer l'entraînement : bash serveur/lancer_getup_v2.sh"
