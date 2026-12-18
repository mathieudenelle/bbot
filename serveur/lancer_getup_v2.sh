#!/usr/bin/env bash
# lancer_getup_v2.sh — lance l'entraînement du relevage v2 dans une session tmux (il continue après la déconnexion SSH).
#   bash serveur/lancer_getup_v2.sh                 # de zéro, 100 M de pas
#   STEPS=60000000 RESUME=runs/getup_v2/ppo_100000000_steps.zip bash serveur/lancer_getup_v2.sh   # reprise
# Suivre :  tmux attach -t getup        (détacher : Ctrl+B puis D)
#           tail -f sim/runs/getup_v2/train.log
#           TensorBoard : tmux attach -t tb   (port 6006 du serveur, voir serveur/README.md)
set -euo pipefail
cd "$(dirname "$0")/.."
RACINE=$(pwd)
COEURS=$(nproc)
ENVS=${ENVS:-$((COEURS * 2))}            # 2 environnements par coeur
STEPS=${STEPS:-100000000}
OUT=${OUT:-runs/getup_v2}
EXTRA=""
if [ -n "${RESUME:-}" ]; then EXTRA="--resume $RESUME"; fi
mkdir -p "sim/$OUT"

CMD="source $RACINE/.venv/bin/activate && cd $RACINE/sim && python train_getup_v2.py --envs $ENVS --steps $STEPS \
 --threads_maj $COEURS --out $OUT $EXTRA 2>&1 | tee -a $OUT/train.log"
tmux new-session -d -s getup "bash -lc '$CMD'"
tmux has-session -t tb 2>/dev/null || \
    tmux new-session -d -s tb "bash -lc 'source $RACINE/.venv/bin/activate && cd $RACINE/sim && tensorboard --logdir runs --port 6006 --bind_all'"
echo "entraînement lancé : $ENVS environnements, $STEPS pas -> sim/$OUT   (tmux attach -t getup)"
echo "TensorBoard : http://<adresse-du-serveur>:6006   (tmux attach -t tb)"
