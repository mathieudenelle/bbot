#!/usr/bin/env bash
# installer.sh — prépare le serveur d'entraînement (Ubuntu Server 26.04, sans écran) pour Bbot.
# Depuis la racine du dépôt :   bash serveur/installer.sh
# venv Python 3.12 dans sim/.venv (via uv : le Python système 26.04 est trop récent pour certaines roues),
# PyTorch CPU + MuJoCo + stable-baselines3 (SANS [extra] : son OpenCV masque le module typing dans les
# sous-processus -> ImportError circulaire), puis test de vitesse de l'environnement de relevage.
set -euo pipefail
cd "$(dirname "$0")/../sim"

sudo apt-get update -q
sudo apt-get install -y -q build-essential git tmux htop curl
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

[ -d .venv ] || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -q "mujoco>=3.3" "gymnasium>=1.0" "stable-baselines3>=2.4" numpy tensorboard

python - <<'PY'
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
PY
echo "Installation terminée. Lancer : bash serveur/lancer_getup_v2.sh"
