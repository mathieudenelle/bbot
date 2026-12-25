#!/usr/bin/env bash
# lancer_saut.sh — saut v3 : run sans surveillance à partir du checkpoint 27,5 M de la v2, puis examen (rapport.txt, robot/).
#   bash serveur/lancer_saut.sh                                  # jusqu'à FIN (heure de Paris)
#   FIN=2026-12-27T08:00 OUT=runs/saut_v3b bash serveur/lancer_saut.sh
#   touch sim/runs/saut_v3/STOP                                  # finir avant l'heure (l'examen se fait quand même)
set -euo pipefail
cd "$(dirname "$0")/.."
RACINE=$(pwd); FIN=${FIN:-2026-12-26T18:00}; OUT=${OUT:-runs/saut_v3}; ENVS=${ENVS:-16}
BASE=${BASE:-runs/saut_v2/ppo_27500016_steps.zip}
if [ "${1:-}" != "boucle" ]; then
    if tmux has-session -t saut 2>/dev/null; then echo "une session « saut » existe déjà : tmux kill-session -t saut"; exit 1; fi
    if tmux has-session -t getup 2>/dev/null; then echo "attention : la session « getup » existe encore ; si elle calcule, le saut ira 2x moins vite"; fi
    if [ -e "sim/$OUT" ]; then echo "sim/$OUT existe déjà : le renommer, ou choisir OUT=..."; exit 1; fi
    if [ ! -f "sim/$BASE" ]; then echo "modèle de départ introuvable : sim/$BASE"; exit 1; fi
    mkdir -p "sim/$OUT"
    tmux new-session -d -s saut "cd '$RACINE' && FIN='$FIN' OUT='$OUT' ENVS='$ENVS' BASE='$BASE' bash serveur/lancer_saut.sh boucle"
    echo "lancé -> sim/$OUT, fin $FIN (Paris). Vérification dans 60 s..."
    sleep 60
    if grep -q "time/total_timesteps\|total_timesteps" "sim/$OUT/train.log" 2>/dev/null; then
        grep "contrôle" "sim/$OUT/train.log"; echo "OK, ça tourne.   suivre : tail -f sim/$OUT/tests.txt"
    else
        echo "PAS ENCORE DE PAS D'ENTRAÎNEMENT, fin du journal :"; tail -25 "sim/$OUT/train.log"
    fi
    exit 0
fi
VENV=$RACINE/sim/.venv; [ -d "$VENV" ] || VENV=$RACINE/.venv
source "$VENV/bin/activate"
cd sim
AIDE=0.0; GRAINE=0
for essai in $(seq 1 12); do
    set +e
    python train_saut.py --envs "$ENVS" --threads_maj "$(nproc)" --out "$OUT" --fin "$FIN" --base "$BASE" --aide "$AIDE" --graine "$GRAINE" --auto 2>&1 | tee -a "$OUT/train.log"
    code=${PIPESTATUS[0]}
    set -e
    echo "$(date -u) essai $essai : code $code" >> "$OUT/boucle.log"
    [ "$code" = 0 ] && break
    if [ "$code" = 3 ]; then                       # aucun saut réussi : on range et on recommence avec un peu d'aide
        mkdir -p "$OUT/echec_$essai"; mv "$OUT"/ppo_* "$OUT"/etat_* "$OUT/echec_$essai/" 2>/dev/null || true
        AIDE=0.3; GRAINE=$essai
    fi
    sleep 10
done
python exam_saut.py --run "$OUT" 2>&1 | tee -a "$OUT/train.log"
