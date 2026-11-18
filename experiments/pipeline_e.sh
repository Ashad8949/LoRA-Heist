#!/bin/bash
# Stage E: does augmented knowledge injection beat verbatim injection?
# Physics of Language Models 3.1 predicts that varied restatements of the same
# fact are what make it extractable. Same QA stage, same dev exam, so the only
# change is the form of the injected text. Steps and tokens are logged so the
# comparison can be read at matched compute.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
RUN=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run

while pgrep -f "[p]ipeline_[cd].sh" >/dev/null; do sleep 20; done
echo "===== earlier stages done, starting stage E"

for B in book01 book02; do
  if [ ! -f "$RUN/aug_v1/$B/coverage.json" ]; then
    echo "===== AUGMENT $B"
    ./runpy.sh augment_corpus.py --book "$B" --out aug_v1 || { echo "AUGMENT FAILED $B"; exit 1; }
  fi
done

for B in book01 book02; do
  for E in 2 4; do
    P="$RUN/bookpass_v2/${B}_r64_attnmlp_e${E}_lr0.0002_aug_v1/adapter"
    if [ ! -f "$P/adapter_config.json" ]; then
      echo "===== AUG BOOKPASS $B e$E"
      ./runpy.sh bookpass_v2.py --book "$B" --r 64 --alpha 128 --targets attnmlp \
          --epochs "$E" --lr 2e-4 --batch 4 --corpus "$RUN/aug_v1/$B" \
          || { echo "AUG BOOKPASS FAILED $B e$E"; continue; }
    fi
    echo "===== AUG QA $B bookpass=e$E"
    ./runpy.sh specialize_v2.py --mode full --book "$B" --seed 42 --epochs 4 --lr 1e-4 \
        --eval dev --bank v3 --tag aug --parent "$P" || echo "AUG QA FAILED $B e$E"
  done
done
echo "===== STAGE E COMPLETE"
./runpy.sh summarize.py fits_aug fits_qasweep
