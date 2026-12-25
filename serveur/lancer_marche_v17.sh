#!/usr/bin/env bash
# lancer_marche_v17.sh — marche tout terrain : long run sans surveillance à partir de la v16, puis examen.
#   bash serveur/lancer_marche_v17.sh                         # jusqu'à FIN (heure de Paris)
#   FIN=2026-12-31T08:00 bash serveur/lancer_marche_v17.sh
#   bash serveur/lancer_marche_v17.sh suite                   # reprendre un run arrêté (redémarrage, FIN repoussée)
#   touch sim/runs/marche_v17/STOP                            # finir avant l'heure (l'examen se fait quand même)
set -euo pipefail
cd "$(dirname "$0")/.."
RACINE=$(pwd); FIN=${FIN:-2026-12-29T08:00}; OUT=${OUT:-runs/marche_v17}; ENVS=${ENVS:-16}
MODE=${1:-neuf}
if [ "$MODE" != "boucle" ]; then
    for s in marche saut getup; do
        if tmux has-session -t $s 2>/dev/null; then echo "la session « $s » tourne encore : tmux kill-session -t $s"; exit 1; fi
    done
    if [ "$MODE" = "neuf" ] && [ -e "sim/$OUT" ]; then echo "sim/$OUT existe déjà : « suite » pour le reprendre, ou choisir OUT=..."; exit 1; fi
    mkdir -p "sim/$OUT"; rm -f "sim/$OUT/STOP"
    avant=$(grep -c total_timesteps "sim/$OUT/train.log" 2>/dev/null || true); avant=${avant:-0}
    tmux new-session -d -s marche "cd '$RACINE' && FIN='$FIN' OUT='$OUT' ENVS='$ENVS' bash serveur/lancer_marche_v17.sh boucle"
    echo "lancé -> sim/$OUT, fin $FIN (Paris). Test de référence de la v16 puis démarrage : jusqu'à 4 min..."
    for i in $(seq 1 48); do
        sleep 5
        n=$(grep -c total_timesteps "sim/$OUT/train.log" 2>/dev/null || true)
        if [ "${n:-0}" -gt "$avant" ]; then
            grep "RÉFÉRENCE" "sim/$OUT/tests.txt" || true
            echo "OK, ça tourne.   suivre : tail -f sim/$OUT/tests.txt"; exit 0
        fi
        tmux has-session -t marche 2>/dev/null || break
    done
    echo "PAS DE PAS D'ENTRAÎNEMENT, fin du journal :"; tail -25 "sim/$OUT/train.log"; exit 1
fi
VENV=$RACINE/sim/.venv; [ -d "$VENV" ] || VENV=$RACINE/.venv
source "$VENV/bin/activate"
cd sim
for essai in $(seq 1 30); do
    set +e
    python train_marche_v17.py --envs "$ENVS" --out "$OUT" --fin "$FIN" --auto 2>&1 | tee -a "$OUT/train.log"
    code=${PIPESTATUS[0]}
    set -e
    echo "$(date -u) essai $essai : code $code" >> "$OUT/boucle.log"
    [ "$code" = 0 ] && break
    sleep 20
done
python exam_marche_v17.py --run "$OUT" 2>&1 | tee -a "$OUT/train.log"
