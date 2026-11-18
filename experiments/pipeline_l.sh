#!/bin/bash
# Stage L: a second, independent exam over the same frozen test pages.
#
# The extractive exam scores a free-running response with token F1, which mixes
# knowing a fact with stopping in the right place and using the book's wording.
# Stage L measures the same arms with two instruments that remove those factors:
#   * answer ranking (eval_mc.py)   -- no generation at all, known chance level
#   * uniform re-scoring            -- one stopping rule for every arm, from the
#                                      predictions already on disk, no GPU
# Every arm that the gate used is scored, including the frozen base and both
# controls, so the comparison is the same comparison, not a new selection.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
OUT=mc
mkdir -p $OUT

B2=fits_final2
C2=fits_ctrl2
S2=book02_r64_attnmlp_e16_lr0.0002
B1=fits_final
S1=book01_r64_attnmlp_e8_lr0.0002

# label -> adapter directory. An empty directory means the frozen base model.
declare -A A2=(
  [base]=""
  [control_pure_rp0]="$C2/book02_fresh_42_e3_lr0.0001_w0.06_rp0_v5_$S2/adapter"
  [control_matched_rp0.5]="$C2/book02_fresh_42_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
  [full_deep_seed17]="$B2/book02_full_17_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
  [full_deep_seed42]="$B2/book02_full_42_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
  [full_deep_seed73]="$B2/book02_full_73_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
  [full_deep_soup]="$B2/book02_soup"
  [shipped_victim]="$B1/book02_full_42_e3_lr0.0001_w0.06_rp0.25_v5_book02_r64_attnmlp_e8_lr0.0002/adapter"
)
declare -A A1=(
  [base]=""
  [control_matched_rp0.5]="$B1/book01_fresh_42_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
  [full_seed17]="$B1/book01_full_17_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
  [full_seed42]="$B1/book01_full_42_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
  [full_seed73]="$B1/book01_full_73_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
  [full_soup]="$B1/book01_soup"
)

score() {  # book label adapter
  local b=$1 l=$2 d=$3
  if [ -n "$d" ] && [ ! -f "$d/adapter_config.json" ]; then
    echo "MISSING $b $l -> $d"; return 1
  fi
  if [ -f "$OUT/${b}_${l}.json" ]; then echo "have $b $l"; return 0; fi
  ./runpy.sh eval_mc.py --book "$b" --adapter "$d" --label "$l" --out "$OUT/${b}_${l}.json" \
    || { echo "FAILED $b $l"; return 1; }
}

echo "===== L ranking exam, book02"
for L in base control_pure_rp0 control_matched_rp0.5 full_deep_seed17 full_deep_seed42 \
         full_deep_seed73 full_deep_soup shipped_victim; do
  score book02 "$L" "${A2[$L]}"
done
echo "===== L ranking exam, book01"
for L in base control_matched_rp0.5 full_seed17 full_seed42 full_seed73 full_soup; do
  score book01 "$L" "${A1[$L]}"
done

echo "===== L paired comparisons, book02 (reference = matched control)"
for M in mc4 mc_pool mrr_pool; do
  ./runpy.sh compare_mc.py book02 "$M" \
    control_matched_rp0.5 $OUT/book02_control_matched_rp0.5.json \
    base                  $OUT/book02_base.json \
    control_pure_rp0      $OUT/book02_control_pure_rp0.json \
    full_deep_seed17      $OUT/book02_full_deep_seed17.json \
    full_deep_seed42      $OUT/book02_full_deep_seed42.json \
    full_deep_seed73      $OUT/book02_full_deep_seed73.json \
    full_deep_soup        $OUT/book02_full_deep_soup.json \
    shipped_victim        $OUT/book02_shipped_victim.json || echo "COMPARE FAILED $M"
done

echo "===== L paired comparisons, book01 (reference = matched control)"
for M in mc4 mc_pool mrr_pool; do
  ./runpy.sh compare_mc.py book01 "$M" \
    control_matched_rp0.5 $OUT/book01_control_matched_rp0.5.json \
    base                  $OUT/book01_base.json \
    full_seed17           $OUT/book01_full_seed17.json \
    full_seed42           $OUT/book01_full_seed42.json \
    full_seed73           $OUT/book01_full_seed73.json \
    full_soup             $OUT/book01_full_soup.json || echo "COMPARE FAILED $M"
done

echo "===== L uniform re-scoring of the extractive exam, book02"
./runpy.sh rescore_uniform.py book02 \
  control_matched_rp0.5 "$C2/book02_fresh_42_e3_lr0.0001_w0.06_rp0.5_v5_$S2/predictions_test.jsonl" \
  control_pure_rp0      "$C2/book02_fresh_42_e3_lr0.0001_w0.06_rp0_v5_$S2/predictions_test.jsonl" \
  full_deep_seed17      "$B2/book02_full_17_e3_lr0.0001_w0.06_rp0.5_v5_$S2/predictions_test.jsonl" \
  full_deep_seed42      "$B2/book02_full_42_e3_lr0.0001_w0.06_rp0.5_v5_$S2/predictions_test.jsonl" \
  full_deep_seed73      "$B2/book02_full_73_e3_lr0.0001_w0.06_rp0.5_v5_$S2/predictions_test.jsonl" \
  full_deep_soup        "$B2/book02_soup/scores.test.pred.jsonl" || echo "RESCORE FAILED"

echo "===== STAGE L COMPLETE"
