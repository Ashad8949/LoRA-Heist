#!/bin/bash
# Choose the whole-book pass recipe on the development exam only.
# Each config trains a book pass, then an identical chapter-QA stage on top.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
B=${1:-book01}
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

run_cfg () {  # rank targets epochs lr
  local r=$1 tg=$2 ep=$3 lr=$4
  local lrn; lrn=$(printf '%g' "$lr")          # match Python's :g formatting
  local p="$BP/${B}_r${r}_${tg}_e${ep}_lr${lrn}/adapter"
  if [ -f "$p/adapter_config.json" ]; then
    echo "===== BOOKPASS exists, reusing: $p"
  else
    echo "===== BOOKPASS r=$r $tg e=$ep lr=$lr"
    ./runpy.sh bookpass_v2.py --book "$B" --r "$r" --alpha $((r*2)) --targets "$tg" \
        --epochs "$ep" --lr "$lr" --batch 4 || { echo "BOOKPASS FAILED"; return 1; }
  fi
  echo "===== QA STAGE on $p"
  ./runpy.sh specialize_v2.py --mode full --book "$B" --seed 42 --epochs 2 --lr 1e-4 \
      --eval dev --parent "$p" --tag sweep || { echo "QA FAILED"; return 1; }
}

run_cfg 16 attn    1 1e-4
run_cfg 16 attn    8 2e-4
run_cfg 64 attnmlp 4 2e-4
run_cfg 64 attnmlp 8 2e-4
echo "===== SWEEP COMPLETE $B"
