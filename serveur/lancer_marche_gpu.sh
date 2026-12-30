#!/usr/bin/env bash
# lancer_marche_gpu.sh — marche tout terrain sur GPU (sim/train_marche_gpu.py), puis examen final (rapport.txt, robot/).
#   bash serveur/lancer_marche_gpu.sh                    # 8 h
#   HEURES=3 bash serveur/lancer_marche_gpu.sh           # autre durée
#   HEURES=12 bash serveur/lancer_marche_gpu.sh suite    # reprendre (HEURES = durée totale, déjà fait compris)
#   touch sim/runs/marche_gpu/STOP                       # finir maintenant (avec l'examen)
set -euo pipefail
cd "$(dirname "$0")/.."
RACINE=$(pwd); HEURES=${HEURES:-8}; OUT=${OUT:-runs/marche_gpu}; BASE=${BASE:-modeles/marche_v17_tour034.zip}; ENVS=${ENVS:-0}
MODE=${1:-neuf}
if [ "$MODE" != "boucle" ]; then
    [ -d sim/.venv-gpu ] || { echo "d'abord : bash serveur/installer_gpu.sh"; exit 1; }
    for s in getup marche; do
        if tmux has-session -t $s 2>/dev/null; then echo "la session « $s » tourne encore : tmux kill-session -t $s"; exit 1; fi
    done
    if [ "$MODE" = "neuf" ] && [ -e "sim/$OUT" ]; then echo "sim/$OUT existe déjà : « suite » pour le reprendre, ou choisir OUT=..."; exit 1; fi
    mkdir -p "sim/$OUT"; rm -f "sim/$OUT/STOP"
    avant=$(grep -c "pas/s" "sim/$OUT/train.log" 2>/dev/null || true); avant=${avant:-0}
    tmux new-session -d -s marche "cd '$RACINE' && HEURES='$HEURES' OUT='$OUT' BASE='$BASE' ENVS='$ENVS' bash serveur/lancer_marche_gpu.sh boucle"
    echo "lancé -> sim/$OUT, $HEURES h. Démarrage : 1 à 5 min..."
    for i in $(seq 1 80); do
        sleep 5
        n=$(grep -c "pas/s" "sim/$OUT/train.log" 2>/dev/null || true)
        if [ "${n:-0}" -gt "$avant" ]; then
            grep "pas/s" "sim/$OUT/train.log" | tail -1
            echo "OK, ça tourne.   suivre : tail -f sim/$OUT/train.log   examens (toutes les 15 min) : cat sim/$OUT/tests.txt"; exit 0
        fi
        tmux has-session -t marche 2>/dev/null || break
    done
    echo "PAS DÉMARRÉ, fin du journal :"; tail -25 "sim/$OUT/train.log"; exit 1
fi
source "$RACINE/sim/.venv-gpu/bin/activate"
cd sim
for essai in $(seq 1 12); do
    set +e
    python -W ignore train_marche_gpu.py --out "$OUT" --base "$BASE" --heures "$HEURES" --envs "$ENVS" --auto 2>&1 | grep --line-buffered -v "^Module " | tee -a "$OUT/train.log"
    code=${PIPESTATUS[0]}
    set -e
    echo "$(date -u) essai $essai : code $code" >> "$OUT/boucle.log"
    [ "$code" = 0 ] && break
    sleep 10
done
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python exam_marche_v17.py --run "$OUT" --ref "$BASE" 2>&1 | tee -a "$OUT/train.log"
