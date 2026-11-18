#!/bin/bash
# Stage J: make Book 02 pass its gate by matching memorisation DEPTH, not epochs.
#
# Diagnosis: the Book 01 curve is non-monotonic in how far the whole-book pass
# fits the text. Partial fitting hurts (Book 01 at loss 0.88 scored below the
# 1-epoch pass), near-total fitting helps (loss 0.099 scored far above it).
# Book 02 is 2.6x larger, so the same 8 epochs only reached loss 0.234 -- the
# harmful middle -- and that is the parent the final Book 02 specialist used.
# Its 16-epoch pass reaches loss 0.011, comparable to Book 01's working depth.
#
# The matched QA-only control is unaffected: it takes only rank, alpha and
# targets from the parent, which are identical for the 8- and 16-epoch passes,
# so the existing control score stays the comparison.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2
P16="$BP/book02_r64_attnmlp_e16_lr0.0002/adapter"
test -f "$P16/adapter_config.json" || { echo "missing 16-epoch Book 02 pass"; exit 1; }

echo "===== J sweep: Book 02 on the deeper whole-book pass"
for RP in 0.25 0.5; do
  echo "===== J book02 parent=e16 replay=$RP"
  ./runpy.sh specialize_v3.py --mode full --book book02 --seed 42 --epochs 3 --lr 1e-4 \
      --replay-frac "$RP" --bank v5 --eval dev --tag j --parent "$P16" \
      || echo "FAILED book02 rp$RP"
done
./runpy.sh summarize.py fits_j

REC=$(./runpy.sh pick_recipe.py book02 fits_j) || { echo "pick failed"; exit 1; }
set -- $REC
LR=$1; RP=$2; EP=$3
echo "===== J selected for Book 02: lr=$LR replay=$RP epochs=$EP"

for S in 17 42 73; do
  echo "===== J FINAL book02 seed=$S"
  ./runpy.sh specialize_v3.py --mode full --book book02 --seed "$S" --epochs "$EP" --lr "$LR" \
      --replay-frac "$RP" --bank v5 --eval both --external --tag final2 --parent "$P16" \
      || echo "FINAL2 FAILED $S"
done

mapfile -t ING < <(ls -d fits_final2/book02_full_*/adapter 2>/dev/null)
if [ "${#ING[@]}" -ge 2 ]; then
  echo "===== J SOUP book02 from ${#ING[@]} ingredients"
  ./runpy.sh soup.py --out fits_final2/book02_soup "${ING[@]}" || echo "SOUP FAILED"
  ./runpy.sh eval_adapter.py --book book02 --adapter fits_final2/book02_soup --bank v5 \
      --splits dev test --external --label book02_soup_deep \
      --out fits_final2/book02_soup/scores.json || echo "SOUP EVAL FAILED"
fi
echo "===== STAGE J COMPLETE"
./runpy.sh summarize.py fits_final2
