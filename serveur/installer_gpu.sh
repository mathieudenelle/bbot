#!/usr/bin/env bash
# installer_gpu.sh — prépare l'entraînement sur GPU (RTX 3060 ou autre NVIDIA) : pilote, environnement Python séparé, vérification, réglage.
#   bash serveur/installer_gpu.sh      # 1er passage : pilote puis « redémarrer » ; 2e passage (après redémarrage) : tout le reste
# L'environnement CPU (sim/.venv) n'est pas touché : le GPU a le sien (sim/.venv-gpu).
set -euo pipefail
cd "$(dirname "$0")/../sim"
export PATH="$HOME/.local/bin:$PATH"

if ! nvidia-smi >/dev/null 2>&1; then
    lspci | grep -qi nvidia || { echo "Aucune carte NVIDIA vue par la machine : carte mal enfoncée, câble 8 broches absent ou alimentation trop faible."; exit 1; }
    sudo apt-get update -q
    sudo apt-get install -y -q ubuntu-drivers-common
    if [ -e /var/lib/bbot_pilote ]; then
        echo "Pilote déjà installé mais inactif. Redémarrer si ce n'est pas fait ; sinon regarder : dmesg | grep -i nvidia ; mokutil --sb-state (Secure Boot)"; exit 1
    fi
    sudo ubuntu-drivers install --gpgpu nvidia:595-server || sudo ubuntu-drivers install
    V=$(ls -d /usr/share/doc/nvidia-utils-* 2>/dev/null | grep -oE '[0-9]+(-server)?$' | sort -V | tail -1 || true)
    command -v nvidia-smi >/dev/null || sudo apt-get install -y -q "nvidia-utils-${V:-595-server}"
    sudo touch /var/lib/bbot_pilote
    echo; echo "Pilote installé. Redémarrer (sudo reboot), puis relancer : bash serveur/installer_gpu.sh"
    exit 0
fi
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv,noheader
VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[ "$VER" -ge 580 ] || { echo "pilote $VER trop ancien (580 minimum pour CUDA 13)"; exit 1; }
LIBRE=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
[ -d .venv-gpu ] || [ "$LIBRE" -ge 15 ] || { echo "seulement $LIBRE Go libres : il en faut 15"; exit 1; }

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
[ -d .venv-gpu ] || uv venv --python 3.12 .venv-gpu
source .venv-gpu/bin/activate
uv pip install -q torch mujoco==4.2.0 mujoco-warp==4.2.0 warp-lang==1.20.1 "stable-baselines3>=2.9" "gymnasium>=1.0" numpy tensorboard
python -c "import torch; assert torch.cuda.is_available(), 'torch ne voit pas le GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

echo; echo "=== même marche sur GPU et sur CPU ? (compilation des noyaux la 1re fois : quelques minutes)"
python -W ignore verif_gpu.py --zip modeles/marche_v17_tour034.zip 2>&1 | grep -v "^Module\|^Warp\|^   "
echo; echo "=== vitesse selon le nombre de robots"
python -W ignore train_marche_gpu.py --banc
echo; echo "Prêt. Lancer : bash serveur/lancer_marche_gpu.sh"
