#!/bin/bash
# Stage H: apply the standard training practices the QA stage was missing
# (warmup + cosine, best-checkpoint selection) and test joint book-text replay.
# Selection on the development exam only.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2

while pgrep -f "[p]ipeline_g.sh|[s]pecialize_v2.py|[b]ank_v5.py" >/dev/null; do sleep 20; done
echo "===== stage G finished"
./runpy.sh summarize.py fits_gsweep 2>/dev/null | tail -12

fit () {  # book epochs lr replay
  echo "===== H $1 e=$2 lr=$3 replay=$4"
  ./runpy.sh specialize_v3.py --mode full --book "$1" --seed 42 --epochs "$2" --lr "$3" \
      --replay-frac "$4" --bank v5 --eval dev --tag h \
      --parent "$BP/$1_r64_attnmlp_e8_lr0.0002/adapter" || echo "FAILED $1 e$2 lr$3 rp$4"
}
for B in book01 book02; do
  fit "$B" 3 1e-4 0      # warmup + cosine + best checkpoint
  fit "$B" 3 2e-4 0      # higher peak, now that decay exists
  fit "$B" 3 1e-4 0.25   # joint book-text replay
done
echo "===== STAGE H COMPLETE"
./runpy.sh summarize.py fits_h
