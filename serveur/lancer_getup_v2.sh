#!/usr/bin/env bash
# lancer_getup_v2.sh — lance l'entraînement du relevage v2 dans une session tmux (il continue après la déconnexion SSH).
#   bash serveur/lancer_getup_v2.sh                 # de zéro, 100 M de pas (~1 200 pas/s sur i5-6500 : ~1 jour)
#   STEPS=60000000 RESUME=runs/getup_v2/ppo_100000000_steps.zip bash serveur/lancer_getup_v2.sh   # reprise
# Suivre :  tmux attach -t getup        (détacher : Ctrl+B puis D)
#           tail -f sim/runs/getup_v2/train.log
#           TensorBoard : tmux attach -t tb   (port 6006 du serveur, voir serveur/README.md)
set -euo pipefail
cd "$(dirname "$0")/.."
RACINE=$(pwd)
COEURS=$(nproc)
ENVS=${ENVS:-$COEURS}                    # i5-6500 : 4 coeurs sans hyper-threading -> 4 environnements
STEPS=${STEPS:-100000000}
OUT=${OUT:-runs/getup_v2}
VENV=$RACINE/sim/.venv; [ -d "$VENV" ] || VENV=$RACINE/.venv
EXTRA=""
if [ -n "${RESUME:-}" ]; then EXTRA="--resume $RESUME"; fi
mkdir -p "sim/$OUT"

CMD="source $VENV/bin/activate && cd $RACINE/sim && python train_getup_v2.py --envs $ENVS --steps $STEPS \
 --threads_maj $COEURS --out $OUT $EXTRA 2>&1 | tee -a $OUT/train.log"
tmux new-session -d -s getup "bash -lc '$CMD'"
tmux has-session -t tb 2>/dev/null || \
    tmux new-session -d -s tb "bash -lc 'source $VENV/bin/activate && cd $RACINE/sim && tensorboard --logdir runs --host 0.0.0.0 --port 6006'"
echo "entraînement lancé : $ENVS environnements, $STEPS pas -> sim/$OUT   (tmux attach -t getup)"
echo "TensorBoard : http://192.168.0.46:6006   (tmux attach -t tb)"
