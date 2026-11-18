#!/bin/bash
# Stage G: pool every validated QA bank, then select bank and learning rate on dev.
# The lower learning rate is tested because the gate showed severe general-knowledge
# forgetting (MMLU psychology 63 -> about 20) and large seed-to-seed variance.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

while pgrep -f "[q]a_gen_qwen|[p]ipeline_f.sh" >/dev/null; do sleep 20; done
echo "===== stage F finished"
grep -E "^(GEN|BANK) " pipeline_f.log | tail -4

if [ ! -f bank_v5_receipt.json ]; then
  echo "===== BANK V5 (pooled)"
  ./runpy.sh bank_v5.py || { echo "BANK V5 FAILED"; exit 1; }
fi

qa () {  # book bank epochs lr
  echo "===== G QA $1 bank=$2 e=$3 lr=$4"
  ./runpy.sh specialize_v2.py --mode full --book "$1" --seed 42 --epochs "$3" --lr "$4" \
      --eval dev --bank "$2" --tag gsweep \
      --parent "$BP/$1_r64_attnmlp_e8_lr0.0002/adapter" || echo "FAILED $1 $2 e$3 lr$4"
}
for B in book01 book02; do
  for BK in v3 v5; do
    qa "$B" "$BK" 2 1e-4
    qa "$B" "$BK" 2 5e-5
  done
  qa "$B" v5 4 5e-5
done
echo "===== STAGE G COMPLETE"
./runpy.sh summarize.py fits_gsweep
