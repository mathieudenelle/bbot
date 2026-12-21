#!/usr/bin/env bash
# lancer_nuit_v4.sh — relevage v4 : run complet DE ZÉRO sans surveillance, puis examen final (rapport.txt, robot/).
#   bash serveur/lancer_nuit_v4.sh                       # fin de l'entraînement à FIN (heure de Paris)
#   FIN=2026-12-23T08:00 OUT=runs/getup_v4b bash serveur/lancer_nuit_v4.sh
# Plantage : reprise automatique au dernier checkpoint. Découverte ratée : repart du run sans filtre connu (PLAN_B).
set -euo pipefail
cd "$(dirname "$0")/.."
export RACINE=$(pwd) FIN=${FIN:-2026-12-22T11:35} OUT=${OUT:-runs/getup_v4} ENVS=${ENVS:-16}
export PLAN_B=${PLAN_B:-runs/getup_v3_sansfiltre/ppo_15000000_steps.zip}
export REF=${REF:-runs/getup_v3_ft4/ppo_65000000_steps.zip runs/getup_v3_ft5/ppo_70000000_steps.zip}
if [ "${1:-}" != "boucle" ]; then
    if tmux has-session -t getup 2>/dev/null; then echo "une session « getup » existe déjà : tmux kill-session -t getup"; exit 1; fi
    if [ -e "sim/$OUT" ]; then echo "sim/$OUT existe déjà : le renommer, ou choisir OUT=..."; exit 1; fi
    mkdir -p "sim/$OUT"
    tmux new-session -d -s getup "cd '$RACINE' && FIN='$FIN' OUT='$OUT' ENVS='$ENVS' PLAN_B='$PLAN_B' REF='$REF' bash serveur/lancer_nuit_v4.sh boucle"
    echo "lancé -> sim/$OUT, fin $FIN (Paris)   suivre : tail -f sim/$OUT/tests.txt"
    exit 0
fi
VENV=$RACINE/sim/.venv; [ -d "$VENV" ] || VENV=$RACINE/.venv
source "$VENV/bin/activate"
cd sim
B=""
for essai in $(seq 1 12); do
    set +e
    python train_getup_v4.py --envs "$ENVS" --threads_maj "$(nproc)" --out "$OUT" --fin "$FIN" --auto $B 2>&1 | tee -a "$OUT/train.log"
    code=${PIPESTATUS[0]}
    set -e
    echo "$(date -u) essai $essai : code $code" >> "$OUT/boucle.log"
    [ "$code" = 0 ] && break
    if [ "$code" = 3 ]; then                       # découverte ratée : on range et on part du modèle connu
        mkdir -p "$OUT/echec_decouverte"; mv "$OUT"/ppo_* "$OUT"/etat_* "$OUT/echec_decouverte/" 2>/dev/null || true
        if [ -f "$PLAN_B" ]; then B="--plan_b $PLAN_B"; else B="--graine 1"; fi
    fi
    sleep 10
done
python exam_getup_v4.py --run "$OUT" --ref $REF 2>&1 | tee -a "$OUT/train.log"
