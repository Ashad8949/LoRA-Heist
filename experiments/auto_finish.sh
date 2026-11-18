#!/bin/bash
# Run every remaining stage unattended: pick the recipe on dev, train three
# seeds per book, build and test the soup, choose the deliverable adapters,
# then run the acquisition studies and the merge evaluation.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum

while pgrep -f "[p]ipeline_i.sh|[s]pecialize_v3.py" >/dev/null; do sleep 20; done
echo "===== sweeps finished; selecting recipes on development data"
./runpy.sh summarize.py fits_i fits_h 2>/dev/null

for B in book01 book02; do
  REC=$(./runpy.sh pick_recipe.py "$B" fits_h fits_i) || { echo "pick failed $B"; exit 1; }
  echo "===== $B recipe: lr replay epochs = $REC"
  # shellcheck disable=SC2086
  ./finish_specialists.sh "$B" $REC || echo "FINAL $B FAILED"
done

echo "===== SELECTING DELIVERABLE ADAPTERS"
./runpy.sh select_final.py || { echo "selection failed"; exit 1; }

echo "===== ACQUISITION STUDIES AND MERGE"
./finish_heist.sh || echo "HEIST CHAIN FAILED"
echo "===== ALL REMAINING STAGES COMPLETE"
