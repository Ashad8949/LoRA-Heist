#!/bin/bash
# Stage A: build the higher-yield bank, then choose the chapter-QA recipe on the
# development exam for both books. Nothing here touches the frozen test exam.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

while pgrep -f "[s]weep_bookpass.sh" >/dev/null; do sleep 15; done
echo "===== book-pass sweep finished"

if [ ! -f bank_v3_receipt.json ]; then
  echo "===== BANK V3"
  ./runpy.sh bank_v3.py || { echo "BANK V3 FAILED"; exit 1; }
fi

# The selected book-pass recipe: modest rank, attention only, 8 epochs.
for B in book01 book02; do
  P="$BP/${B}_r16_attn_e8_lr0.0002/adapter"
  if [ ! -f "$P/adapter_config.json" ]; then
    echo "===== BOOKPASS $B r16 attn e8"
    ./runpy.sh bookpass_v2.py --book "$B" --r 16 --alpha 32 --targets attn \
        --epochs 8 --lr 2e-4 --batch 4 || { echo "BOOKPASS $B FAILED"; exit 1; }
  fi
done

qa () {  # book epochs lr
  echo "===== QA $1 e=$2 lr=$3 bank=v3"
  ./runpy.sh specialize_v2.py --mode full --book "$1" --seed 42 --epochs "$2" --lr "$3" \
      --eval dev --bank v3 --tag qasweep \
      --parent "$BP/$1_r16_attn_e8_lr0.0002/adapter" || echo "QA $1 e$2 lr$3 FAILED"
}
for B in book01 book02; do
  qa "$B" 2 1e-4
  qa "$B" 4 1e-4
  qa "$B" 8 1e-4
  qa "$B" 4 2e-4
done
echo "===== STAGE A COMPLETE"
./runpy.sh summarize.py qasweep
