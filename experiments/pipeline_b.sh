#!/bin/bash
# Stage B: extend the book-pass epoch curve past the point where memorisation
# started to pay off, and vary the chapter-QA stage on the higher-yield bank.
# Selection uses the development exam only.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

while pgrep -f "[b]ank_v3.py" >/dev/null; do sleep 15; done
echo "===== bank v3 ready"
head -c 400 bank_v3.log | tail -c 200

bookpass () {  # book rank targets epochs lr
  local lrn; lrn=$(printf '%g' "$5")
  local p="$BP/$1_r$2_$3_e$4_lr${lrn}/adapter"
  if [ ! -f "$p/adapter_config.json" ]; then
    echo "===== BOOKPASS $1 r$2 $3 e$4 lr$5"
    ./runpy.sh bookpass_v2.py --book "$1" --r "$2" --alpha $(($2*2)) --targets "$3" \
        --epochs "$4" --lr "$5" --batch 4 || { echo "BOOKPASS FAILED $1 e$4"; return 1; }
  fi
  echo "$p"
}

qa () {  # parent_path book qa_epochs qa_lr
  echo "===== QA $2 e=$3 lr=$4 parent=$(basename "$(dirname "$1")")"
  ./runpy.sh specialize_v2.py --mode full --book "$2" --seed 42 --epochs "$3" --lr "$4" \
      --eval dev --bank v3 --tag qasweep --parent "$1" || echo "QA FAILED $2 e$3"
}

# Longer book passes, each followed by the same short QA stage.
for E in 12 16; do
  P=$(bookpass book01 64 attnmlp "$E" 2e-4 | tail -1) && qa "$P" book01 2 1e-4
done

# QA-stage variation at the 8-epoch book pass.
P8="$BP/book01_r64_attnmlp_e8_lr0.0002/adapter"
qa "$P8" book01 4 1e-4
qa "$P8" book01 8 1e-4

echo "===== STAGE B COMPLETE"
./runpy.sh summarize.py qasweep
