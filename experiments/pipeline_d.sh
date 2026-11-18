#!/bin/bash
# Stage D: the specialist quality gate.
# Recipe is now LOCKED from development selection: whole-book pass r64 on
# attention+MLP for 8 epochs at lr 2e-4, then 2 epochs of chapter QA at lr 1e-4.
# Arms per book:
#   base    frozen backbone                      (pre-existing knowledge)
#   parent  whole-book pass only                 (reading without QA practice)
#   fresh   chapter QA only, matched capacity    (isolates the book pass)
#   full    whole-book pass + chapter QA         (the specialist)
# The frozen test exam is scored here for the first time, after selection is closed.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

while pgrep -f "[p]ipeline_c.sh" >/dev/null; do sleep 15; done
echo "===== stage C done, starting stage D (quality gate)"

for B in book01 book02; do
  P="$BP/${B}_r64_attnmlp_e8_lr0.0002/adapter"
  if [ ! -f "$P/adapter_config.json" ]; then echo "MISSING book pass for $B"; continue; fi
  for M in base parent; do
    echo "===== GATE $B $M"
    ./runpy.sh specialize_v2.py --mode "$M" --book "$B" --seed 42 --epochs 2 --lr 1e-4 \
        --eval both --external --bank v3 --tag gate --parent "$P" || echo "FAILED $B $M"
  done
  for S in 17 42 73; do
    for M in fresh full; do
      echo "===== GATE $B $M seed=$S"
      ./runpy.sh specialize_v2.py --mode "$M" --book "$B" --seed "$S" --epochs 2 --lr 1e-4 \
          --eval both --external --bank v3 --tag gate --parent "$P" || echo "FAILED $B $M $S"
    done
  done
done
echo "===== STAGE D COMPLETE"
./runpy.sh summarize.py fits_gate
