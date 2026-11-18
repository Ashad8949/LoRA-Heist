#!/bin/bash
# Final specialist runs: three seeds at the selected recipe, then a model soup,
# then one scoring pass on the frozen test exam and the external MMLU check.
# Usage: finish_specialists.sh BOOK LR REPLAY [EPOCHS]
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2
B=$1; LR=$2; RP=$3; EP=${4:-3}
P="$BP/${B}_r64_attnmlp_e8_lr0.0002/adapter"

for S in 17 42 73; do
  echo "===== FINAL $B seed=$S lr=$LR replay=$RP"
  ./runpy.sh specialize_v3.py --mode full --book "$B" --seed "$S" --epochs "$EP" --lr "$LR" \
      --replay-frac "$RP" --bank v5 --eval both --external --tag final --parent "$P" \
      || { echo "FINAL FAILED $B $S"; exit 1; }
done

# Matched control at the same recipe: chapter QA with no whole-book pass.
echo "===== FINAL CONTROL $B (QA only)"
./runpy.sh specialize_v3.py --mode fresh --book "$B" --seed 42 --epochs "$EP" --lr "$LR" \
    --replay-frac "$RP" --bank v5 --eval both --external --tag final --parent "$P" \
    || echo "CONTROL FAILED $B"

mapfile -t ING < <(ls -d fits_final/${B}_full_*/adapter 2>/dev/null)
echo "===== SOUP $B from ${#ING[@]} ingredients"
if [ "${#ING[@]}" -ge 2 ]; then
  ./runpy.sh soup.py --out "fits_final/${B}_soup" "${ING[@]}" || echo "SOUP FAILED $B"
  ./runpy.sh eval_adapter.py --book "$B" --adapter "fits_final/${B}_soup" --bank v5 \
      --splits dev test --external --label "${B}_soup" \
      --out "fits_final/${B}_soup/scores.json" || echo "SOUP EVAL FAILED $B"
fi
echo "===== FINAL $B COMPLETE"
