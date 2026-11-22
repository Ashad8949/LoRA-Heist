#!/bin/bash
# Stage U: two reviewer controls.
#
#   U1  Is the password lock broken by MERGING, or just by SCALING?
#       The locked adapter alone at 0.25 / 0.5 / 0.75 / 1.0 (no attacker, no key),
#       and its exact average with the attacker. Compared with the PEFT TIES merge
#       (lockties_nokey) and the key (locked_key) from stage P.
#   U2  Is the exact-sum damage interference from the attacker's knowledge, or
#       just a bigger update? victim + a random adapter with the attacker's
#       per-module norm (2 seeds), and attacker + a random adapter with the
#       victim's norm (2 seeds); compared with the real exact sum (mv_cat).
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
T=./runpy.sh
R=/mnt/dataset_storage/ashad/projects/lora_heist/ext
C=$R/controls
ATT=fits_final/book01_soup
VIC=/home/siddhant/ashad/LoRA-Heist/.build/course_final/verified_control/runs/exposed-02/acquired
LOCK=$R/lock/adapter
log() { echo "===== U $(date +%H:%M) $*"; }
keep() { grep -E "^(EVAL|MC|DIAG|SAVED|RANDOM)|Error|Traceback|assert"; }
export HF_HUB_OFFLINE=1
mkdir -p $C $R/eval $R/diag

log "U1 build"
CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py --attacker $ATT --victim $LOCK --out $C/lock --only none \
    --weighted 0.25,0.25,0,0 0.5,0.5,0,0 0.75,0.75,0,0 1,1,0,0 0.5,0.5,0.5,0.5 2>&1 | keep
log "U2 build"
for s in 1 2; do
  CUDA_VISIBLE_DEVICES= $T $PWD/random_like.py --source $ATT --out $C/rand_att_s$s --seed $s 2>&1 | keep
  CUDA_VISIBLE_DEVICES= $T $PWD/random_like.py --source $VIC --out $C/rand_vic_s$s --seed $s 2>&1 | keep
  CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py --attacker $C/rand_att_s$s --victim $VIC --out $C/vic_plus_rand_s$s \
      --only none --weighted 1,1,1,1 2>&1 | keep
  CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py --attacker $ATT --victim $C/rand_vic_s$s --out $C/att_plus_rand_s$s \
      --only none --weighted 1,1,1,1 2>&1 | keep
done

log "U1 score"
for w in 0.25_0.25_0_0 0.5_0.5_0_0 0.75_0.75_0_0 1_1_0_0 0.5_0.5_0.5_0.5; do
  l=lockctl_$w; d=$C/lock/w_$w
  [ -f $R/eval/book02_$l.mc.json ] || $T eval_mc.py --book book02 --adapter $d --label $l --out $R/eval/book02_$l.mc.json 2>&1 | keep
  [ -f $R/eval/book02_$l.json ] || $T eval_adapter.py --book book02 --adapter $d --splits test --label $l \
      --out $R/eval/book02_$l.json 2>&1 | keep
  [ -f $R/diag/book02_$l.json ] || $T diagnose.py --book book02 --adapter $d --label $l --out $R/diag/book02_$l.json 2>&1 | keep
done

log "U2 score"
for s in 1 2; do
  for b in book02 book01; do
    [ -f $R/diag/${b}_vic_plus_rand_s$s.json ] || $T diagnose.py --book $b --adapter $C/vic_plus_rand_s$s/w_1_1_1_1 \
        --label vic_plus_rand_s$s --out $R/diag/${b}_vic_plus_rand_s$s.json 2>&1 | keep
    [ -f $R/diag/${b}_att_plus_rand_s$s.json ] || $T diagnose.py --book $b --adapter $C/att_plus_rand_s$s/w_1_1_1_1 \
        --label att_plus_rand_s$s --out $R/diag/${b}_att_plus_rand_s$s.json 2>&1 | keep
  done
  [ -f $R/eval/book02_vic_plus_rand_s$s.json ] || $T eval_adapter.py --book book02 --adapter $C/vic_plus_rand_s$s/w_1_1_1_1 \
      --splits test --label vic_plus_rand_s$s --out $R/eval/book02_vic_plus_rand_s$s.json 2>&1 | keep
  [ -f $R/eval/book01_att_plus_rand_s$s.json ] || $T eval_adapter.py --book book01 --adapter $C/att_plus_rand_s$s/w_1_1_1_1 \
      --splits test --label att_plus_rand_s$s --out $R/eval/book01_att_plus_rand_s$s.json 2>&1 | keep
done
log "STAGE U COMPLETE"
