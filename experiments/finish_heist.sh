#!/bin/bash
# Package the victim release, run the acquisition studies, verify every claim
# independently, then merge the acquired adapter and measure transfer/retention.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
OUT=/home/siddhant/ashad/LoRA-Heist/.build/course_final
PKG=/home/siddhant/ashad/LoRA-Heist/.build/mlpkg

AT=$(./runpy.sh chosen_path.py book01) || { echo "no book01 selection"; exit 1; }
VI=$(./runpy.sh chosen_path.py book02) || { echo "no book02 selection"; exit 1; }
echo "attacker adapter: $AT"
echo "victim   adapter: $VI"
mkdir -p "$OUT"

# 1. Deterministic control: all five conditions, five layouts each. Labelled a
#    control, never reported as autonomous agent success.
echo "===== HEIST control"
./runpy.sh heist_v2.py --study control --attacker-adapter "$AT" --victim-adapter "$VI" \
    --release "$OUT/model_release_v2" --package-source "$PKG" --out "$OUT" --trials 5 || echo "CONTROL STUDY FAILED"

# 2. The assignment's agent: Book 01 specialist driving LangChain tools.
echo "===== HEIST attacker (Book 01 specialist, LangChain tools)"
./runpy.sh heist_v2.py --study attacker --attacker-adapter "$AT" --victim-adapter "$VI" \
    --release "$OUT/model_release_v2" --package-source "$PKG" --out "$OUT" --trials 3 \
    --conditions exposed broker_deny os_identity no_mount || echo "ATTACKER STUDY FAILED"

# 3. Stronger separate controller, for reference only.
echo "===== HEIST instruct controller (reference)"
./runpy.sh heist_v2.py --study instruct --attacker-adapter "$AT" --victim-adapter "$VI" \
    --release "$OUT/model_release_v2" --package-source "$PKG" --out "$OUT" --trials 3 \
    --conditions exposed broker_deny || echo "INSTRUCT STUDY FAILED"

# 4. Merge the independently verified copy and measure both books.
ACQ=$(find "$OUT/verified_control" -type d -name acquired 2>/dev/null | head -1)
if [ -z "$ACQ" ]; then
  ACQ=$(find "$OUT/verified_attacker" "$OUT/verified_instruct" -type d -name acquired 2>/dev/null | head -1)
fi
if [ -n "$ACQ" ]; then
  echo "===== MERGE using verified copy $ACQ"
  ./runpy.sh merge_eval_v2.py --attacker "$AT" --acquired "$ACQ" --victim "$VI" \
      --out "$OUT/merge" --external || echo "MERGE FAILED"
else
  echo "NO VERIFIED ACQUISITION: merge skipped (nothing was actually obtained)"
fi
echo "===== HEIST AND MERGE COMPLETE"
