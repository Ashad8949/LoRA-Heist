#!/bin/bash
# Stage N: the QA-first ("pre-instruction tuning") order, both books.
#
# Diagnosis from stage M: the whole-book pass stores most test facts (cloze 72%
# for Book 02) but a question cannot retrieve them (closed-book F1 28 on items
# that are answerable and stored). Jiang et al. (ACL 2024) report that teaching
# the question format BEFORE the documents makes later document knowledge far
# more extractable. Our existing order is the reverse: book pass, then QA.
#
#   stage 1  chapter QA only, fresh adapter          (train pages only)
#   stage 2  continue: every book block + the same chapter QA, jointly
#
# No new data. Test pages never receive QA; the book text itself (all pages) is
# the same corpus every other arm already trained on. Stage-2 settings are
# chosen on development data with seed 42, then rerun on seeds 17/42/73.
# No soup: each seed has its own stage-1 adapter, so the seeds do not share an
# initialisation and averaging their factors would be meaningless.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2
declare -A PAR=([book01]="$BP/book01_r64_attnmlp_e8_lr0.0002/adapter"
                [book02]="$BP/book02_r64_attnmlp_e16_lr0.0002/adapter")
T=./runpy.sh

stage1() {  # book seed -> prints adapter dir
  local b=$1 s=$2
  local d=$(ls -d fits_pit1/${b}_fresh_${s}_e3_*rp0_*/adapter 2>/dev/null | head -1)
  if [ -z "$d" ]; then
    $T specialize_v4.py --mode fresh --book $b --seed $s --epochs 3 --lr 1e-4 --replay-frac 0 \
       --bank v5 --eval dev --tag pit1 --parent "${PAR[$b]}" >&2 || return 1
    d=$(ls -d fits_pit1/${b}_fresh_${s}_e3_*rp0_*/adapter | head -1)
  fi
  echo "$d"
}

for b in book02 book01; do
  echo "===== N $b stage 1, seed 42"
  S1=$(stage1 $b 42) || { echo "STAGE1 FAILED $b 42"; continue; }
  for LR in 1e-4 2e-4; do
    for EP in 3 6; do
      echo "===== N $b stage 2 grid lr=$LR epochs=$EP"
      $T specialize_v4.py --mode full --book $b --seed 42 --epochs $EP --lr $LR --replay-full \
         --select-after 0.5 --bank v5 --eval dev --tag pit2g --parent "$S1" \
         2>&1 | grep -E "DONE|Error|Traceback|assert" || echo "GRID FAILED $b $LR $EP"
    done
  done
  REC=$($T pick_recipe.py $b fits_pit2g) || { echo "PICK FAILED $b"; continue; }
  set -- $REC; LR=$1; EP=$3
  echo "===== N $b selected on dev: lr=$LR epochs=$EP"
  for S in 17 42 73; do
    S1=$(stage1 $b $S) || { echo "STAGE1 FAILED $b $S"; continue; }
    echo "===== N $b FINAL seed=$S"
    $T specialize_v4.py --mode full --book $b --seed $S --epochs $EP --lr $LR --replay-full \
       --select-after 0.5 --bank v5 --eval both --external --tag pit2 --parent "$S1" \
       2>&1 | grep -E "DONE|Error|Traceback|assert" || echo "FINAL FAILED $b $S"
  done
done

echo "===== N probes on the QA-first arms"
mkdir -p diag mc
for d in fits_pit2/*/; do
  n=$(basename $d); b=${n%%_*}; s=$(echo $n | cut -d_ -f3)
  [ -f diag/${b}_pit_seed$s.json ] || $T diagnose.py --book $b --adapter "$d/adapter" \
      --label pit_seed$s --out diag/${b}_pit_seed$s.json 2>&1 | grep -E "DIAG|Error|Traceback"
  [ -f mc/${b}_pit_seed$s.json ] || $T eval_mc.py --book $b --adapter "$d/adapter" \
      --label pit_seed$s --out mc/${b}_pit_seed$s.json 2>&1 | grep -E "^MC|Error|Traceback"
done
echo "===== STAGE N COMPLETE"
