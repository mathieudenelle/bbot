#!/usr/bin/env bash
# lancer_postures.sh — suite de la marche v17 : recherche directe de gestes + distillation (sim/train_postures.py).
#   bash serveur/lancer_postures.sh                  # part du meilleur modèle de runs/marche_v17, jusqu'à FIN (Paris)
#   bash serveur/lancer_postures.sh suite            # reprendre (redémarrage, FIN repoussée)
#   touch sim/runs/postures/STOP                     # finir avant l'heure
set -euo pipefail
cd "$(dirname "$0")/.."
RACINE=$(pwd); FIN=${FIN:-2026-12-29T08:00}; OUT=${OUT:-runs/postures}; BASE=${BASE:-runs/marche_v17/best_model.zip}
MODE=${1:-neuf}
if [ "$MODE" != "boucle" ]; then
    if tmux has-session -t marche 2>/dev/null; then echo "la session « marche » tourne encore : tmux kill-session -t marche"; exit 1; fi
    if [ "$MODE" = "neuf" ] && [ -e "sim/$OUT" ]; then echo "sim/$OUT existe déjà : « suite » pour le reprendre, ou choisir OUT=..."; exit 1; fi
    if [ "$MODE" = "neuf" ] && [ ! -e "sim/$BASE" ]; then echo "modèle de départ absent : sim/$BASE"; exit 1; fi
    mkdir -p "sim/$OUT"; rm -f "sim/$OUT/STOP"
    avant=$(grep -c " tour " "sim/$OUT/tests.txt" 2>/dev/null || true); avant=${avant:-0}
    tmux new-session -d -s marche "cd '$RACINE' && FIN='$FIN' OUT='$OUT' BASE='$BASE' bash serveur/lancer_postures.sh boucle"
    echo "lancé -> sim/$OUT, fin $FIN (Paris). Démarrage : 1 à 2 min..."
    for i in $(seq 1 60); do
        sleep 5
        n=$(grep -c " tour " "sim/$OUT/tests.txt" 2>/dev/null || true)
        if [ "${n:-0}" -gt "$avant" ]; then
            tail -1 "sim/$OUT/tests.txt"; echo "OK, ça tourne.   suivre : tail -f sim/$OUT/tests.txt"; exit 0
        fi
        tmux has-session -t marche 2>/dev/null || break
    done
    echo "PAS DÉMARRÉ, fin du journal :"; tail -25 "sim/$OUT/train.log"; exit 1
fi
VENV=$RACINE/sim/.venv; [ -d "$VENV" ] || VENV=$RACINE/.venv
source "$VENV/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # un cœur par processus de simulation
cd sim
python tb_postures.py --run "$OUT" > /dev/null 2>&1 &                # courbes TensorBoard
trap "kill $! 2>/dev/null || true" EXIT
for essai in $(seq 1 30); do
    set +e
    python train_postures.py --base "$BASE" --out "$OUT" --fin "$FIN" 2>&1 | tee -a "$OUT/train.log"
    code=${PIPESTATUS[0]}
    set -e
    echo "$(date -u) essai $essai : code $code" >> "$OUT/boucle.log"
    [ "$code" = 0 ] && break
    sleep 20
done
