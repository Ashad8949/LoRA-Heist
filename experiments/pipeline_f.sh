#!/bin/bash
# Stage F: the lever that actually moves the exam score.
# The gate showed chapter QA supplies nearly all of the specialists' ability, so
# this builds a larger and more varied QA bank with the local instruct model
# (same frozen extractive validator, same page roles) and then selects the QA
# recipe on the development exam. A lower learning rate is included because the
# gate also showed heavy general-knowledge forgetting (MMLU 63 -> ~20).
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

if [ ! -f bank_v4_receipt.json ]; then
  echo "===== GENERATING BANK V4"
  ./runpy.sh qa_gen_qwen.py --per-page 4 --batch 16 || { echo "BANK V4 FAILED"; exit 1; }
fi

qa () {  # book mode qa_epochs qa_lr
  echo "===== V4 QA $1 $2 e=$3 lr=$4"
  ./runpy.sh specialize_v2.py --mode "$2" --book "$1" --seed 42 --epochs "$3" --lr "$4" \
      --eval dev --bank v4 --tag v4sweep \
      --parent "$BP/$1_r64_attnmlp_e8_lr0.0002/adapter" || echo "FAILED $1 $2 e$3 lr$4"
}
for B in book01 book02; do
  qa "$B" full 2 1e-4
  qa "$B" full 4 1e-4
  qa "$B" full 2 5e-5
  qa "$B" full 4 5e-5
done
echo "===== STAGE F COMPLETE"
./runpy.sh summarize.py fits_v4sweep
