#!/usr/bin/env bash
# lancer_getup_v5.sh — relevage v5 : adapte la v4 au corps proto_v6, puis examen final (rapport.txt, robot/).
#   bash serveur/lancer_getup_v5.sh                              # jusqu'à FIN (heure de Paris)
#   FIN=2026-12-28T20:00 bash serveur/lancer_getup_v5.sh suite   # reprendre au dernier checkpoint / repousser la fin
set -euo pipefail
cd "$(dirname "$0")/.."
RACINE=$(pwd); FIN=${FIN:-2026-12-28T12:00}; OUT=${OUT:-runs/getup_v5}; ENVS=${ENVS:-16}
BASE=${BASE:-runs/getup_v4/robot/best_model.zip}; MODE=${1:-neuf}
if [ "$MODE" != "boucle" ]; then
    for s in getup marche; do
        if tmux has-session -t $s 2>/dev/null; then echo "la session « $s » tourne encore : tmux kill-session -t $s"; exit 1; fi
    done
    if [ "$MODE" = "neuf" ] && [ -e "sim/$OUT" ]; then echo "sim/$OUT existe déjà : « suite » pour le reprendre, ou choisir OUT=..."; exit 1; fi
    if [ "$MODE" = "neuf" ] && [ ! -e "sim/$BASE" ]; then echo "modèle de départ absent : sim/$BASE"; exit 1; fi
    mkdir -p "sim/$OUT"
    avant=$(grep -c total_timesteps "sim/$OUT/train.log" 2>/dev/null || true); avant=${avant:-0}
    tmux new-session -d -s getup "cd '$RACINE' && FIN='$FIN' OUT='$OUT' ENVS='$ENVS' BASE='$BASE' bash serveur/lancer_getup_v5.sh boucle"
    echo "lancé -> sim/$OUT, fin $FIN (Paris). Démarrage : ~1 min..."
    for i in $(seq 1 40); do
        sleep 5
        n=$(grep -c total_timesteps "sim/$OUT/train.log" 2>/dev/null || true)
        if [ "${n:-0}" -gt "$avant" ]; then echo "OK, ça tourne.   suivre : tail -f sim/$OUT/tests.txt   (1er test vers 2,5 M de pas)"; exit 0; fi
        tmux has-session -t getup 2>/dev/null || break
    done
    echo "PAS DÉMARRÉ, fin du journal :"; tail -25 "sim/$OUT/train.log"; exit 1
fi
VENV=$RACINE/sim/.venv; [ -d "$VENV" ] || VENV=$RACINE/.venv
source "$VENV/bin/activate"
cd sim
for essai in $(seq 1 12); do
    set +e
    python train_getup_v5.py --envs "$ENVS" --threads_maj "$(nproc)" --base "$BASE" --out "$OUT" --fin "$FIN" --auto 2>&1 | tee -a "$OUT/train.log"
    code=${PIPESTATUS[0]}
    set -e
    echo "$(date -u) essai $essai : code $code" >> "$OUT/boucle.log"
    [ "$code" = 0 ] && break
    sleep 10
done
GETUP_XML=proto_v6.xml python exam_getup_v4.py --run "$OUT" --ref "$BASE" 2>&1 | tee -a "$OUT/train.log"
