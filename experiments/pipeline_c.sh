#!/bin/bash
# Stage C: complete the book-pass curve on ONE dev exam (v3) for both books.
# Every number below is comparable because the bank and the dev exam are fixed.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

while pgrep -f "[p]ipeline_b.sh" >/dev/null; do sleep 15; done
echo "===== stage B done, starting stage C"

bookpass () {  # book epochs
  local p="$BP/$1_r64_attnmlp_e$2_lr0.0002/adapter"
  if [ ! -f "$p/adapter_config.json" ]; then
    echo "===== BOOKPASS $1 r64 attnmlp e$2"
    ./runpy.sh bookpass_v2.py --book "$1" --r 64 --alpha 128 --targets attnmlp \
        --epochs "$2" --lr 2e-4 --batch 4 || { echo "BOOKPASS FAILED $1 e$2"; return 1; }
  fi
}
qa () {  # book bookpass_epochs qa_epochs
  echo "===== QA $1 bookpass=e$2 qa_epochs=$3"
  ./runpy.sh specialize_v2.py --mode full --book "$1" --seed 42 --epochs "$3" --lr 1e-4 \
      --eval dev --bank v3 --tag qasweep \
      --parent "$BP/$1_r64_attnmlp_e$2_lr0.0002/adapter" || echo "QA FAILED $1 e$2 q$3"
}

# Book 01: fill the gap at 8 epochs, then the best pass with the better QA length.
qa book01 8 2
qa book01 16 4

# Book 02 is the victim model and the weaker one: give it the same treatment.
for E in 8 16; do
  bookpass book02 "$E" && qa book02 "$E" 2
done
qa book02 16 4

echo "===== STAGE C COMPLETE"
./runpy.sh summarize.py fits_qasweep
