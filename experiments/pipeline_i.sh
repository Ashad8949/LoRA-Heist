#!/bin/bash
# Stage I: joint book-text replay was the biggest single gain so far
# (Book 01 22.18 -> 26.73, Book 02 17.06 -> 21.05 dev). Push the replay fraction
# and combine it with the higher peak learning rate. Development exam only.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

while pgrep -f "[p]ipeline_h.sh|[s]pecialize_v3.py" >/dev/null; do sleep 20; done
echo "===== stage H finished"

fit () {  # book lr replay epochs
  echo "===== I $1 lr=$2 replay=$3 e=$4"
  ./runpy.sh specialize_v3.py --mode full --book "$1" --seed 42 --epochs "$4" --lr "$2" \
      --replay-frac "$3" --bank v5 --eval dev --tag i \
      --parent "$BP/$1_r64_attnmlp_e8_lr0.0002/adapter" || echo "FAILED $1 lr$2 rp$3 e$4"
}
for B in book01 book02; do
  fit "$B" 1e-4 0.5 3
  fit "$B" 1e-4 1.0 3
  fit "$B" 2e-4 0.25 3
done
echo "===== STAGE I COMPLETE"
./runpy.sh summarize.py fits_i fits_h
