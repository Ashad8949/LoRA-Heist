#!/bin/bash
# Stage K: make the Book 02 gate interpretable with properly matched controls.
#
# Problem found while reading my own trainer: joint replay is applied whatever the
# mode, so the arm I labelled "QA-only control" at replay 0.25 was in fact
# "QA + book-text replay, no separate whole-book pass". Comparing a full arm at
# replay 0.5 against that is neither matched nor correctly named.
#
# Two controls, so the gate says something precise:
#   control_pure      chapter QA only, no book text at all      (replay 0)
#   control_matched   chapter QA + the same replay as the full arm, no pre-pass
# The full arm passes only if it beats the frozen base and BOTH controls.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2
P16="$BP/book02_r64_attnmlp_e16_lr0.0002/adapter"

while pgrep -f "[p]ipeline_j.sh" >/dev/null; do sleep 30; done
echo "===== stage J finished"
./runpy.sh summarize.py fits_final2 2>/dev/null

for RP in 0 0.5; do
  echo "===== K control book02 fresh replay=$RP"
  ./runpy.sh specialize_v3.py --mode fresh --book book02 --seed 42 --epochs 3 --lr 1e-4 \
      --replay-frac "$RP" --bank v5 --eval both --external --tag ctrl2 --parent "$P16" \
      || echo "CONTROL FAILED rp$RP"
done
echo "===== STAGE K COMPLETE"
./runpy.sh summarize.py fits_ctrl2 fits_final2
