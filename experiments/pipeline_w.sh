#!/bin/bash
# Stage W: replicate the three central results on a second backbone, Llama-3.2-3B
# (same tokenizer as the 1B, so the book corpora and exams are reused unchanged).
#
#   W1  whole-book pass, both books (rank 64, attention + MLP, 8 epochs, lr 2e-4)
#   W2  Active Reading from the book pass, both books (lr 5e-5, 3 epochs)
#       + earlier-style specialist for Book 02 (book pass + chapter questions only)
#   W3  merges of the 3B attacker and victim: exact average, exact sum,
#       victim + random update of the attacker's norm
#   W4  password lock on the 3B victim; lock alone at 0.5, lock + attacker, lock + random
#   W5  scoring with the same probes and exams as the 1B
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
T=./runpy.sh
R=/mnt/dataset_storage/ashad/projects/lora_heist/ext
E=$R/ar
W=$R/b3
RUN=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run
export LH_BASE_MODEL=meta-llama/Llama-3.2-3B
export LH_BASE_REVISION=13afe5124825b4f3751f836b40dafda64c1ed062
export LH_GRAD_CKPT=1
export HF_HUB_OFFLINE=1
log() { echo "===== W $(date +%H:%M) $*"; }
keep() { grep -E "^(EVAL|MC|X2|DIAG|DATA|TRAINED|LOCKED|SAVED|RANDOM)|  eval|epoch|Error|Traceback|assert|out of memory"; }
mkdir -p $W/fits $R/eval $R/diag

log "W1 book pass"
for b in book02 book01; do
  ls $RUN/bookpass_3b/${b}_r64_attnmlp_e8_lr0.0002/adapter/adapter_model.safetensors >/dev/null 2>&1 || \
    $T bookpass_v2.py --book $b --r 64 --alpha 128 --targets attnmlp --epochs 8 --lr 2e-4 --tag 3b 2>&1 | keep
done
BP2=$RUN/bookpass_3b/book02_r64_attnmlp_e8_lr0.0002/adapter
BP1=$RUN/bookpass_3b/book01_r64_attnmlp_e8_lr0.0002/adapter
[ -f $BP2/adapter_model.safetensors ] && [ -f $BP1/adapter_model.safetensors ] || { log "BOOK PASS FAILED"; exit 1; }

log "W2 specialists"
for b in book02 book01; do
  BPb=$RUN/bookpass_3b/${b}_r64_attnmlp_e8_lr0.0002/adapter
  [ -f $W/fits/${b}_arbp/adapter/adapter_model.safetensors ] || $T $PWD/specialize_ar.py --book $b --gen $E/gen \
      --out $W/fits/${b}_arbp --formats facts paraphrase --seed 42 --lr 5e-5 --epochs 3 --parent $BPb 2>&1 | keep
done
[ -f $W/fits/book02_early/adapter/adapter_model.safetensors ] || $T $PWD/specialize_ar.py --book book02 --gen $E/gen \
    --out $W/fits/book02_early --formats none --qwen-qa 0 --seed 42 --lr 1e-4 --epochs 3 --parent $BP2 2>&1 | keep
VIC=$W/fits/book02_arbp/adapter
ATT=$W/fits/book01_arbp/adapter

log "W3 merges"
[ -f $W/merge/linear_delta/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py \
    --attacker $ATT --victim $VIC --out $W/merge --only cat linear_delta 2>&1 | keep
[ -f $W/rand_att/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T $PWD/random_like.py --source $ATT \
    --out $W/rand_att --seed 1 2>&1 | keep
[ -f $W/vic_plus_rand/w_1_1_1_1/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py \
    --attacker $W/rand_att --victim $VIC --out $W/vic_plus_rand --only none --weighted 1,1,1,1 2>&1 | keep

log "W4 lock"
[ -f $W/lock/adapter/adapter_model.safetensors ] || $T lock.py --parent $BP2 --replay 0.25 --out $W/lock 2>&1 | keep
LOCK=$W/lock/adapter
[ -f $W/lockctl/w_0.5_0.5_0.5_0.5/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py \
    --attacker $ATT --victim $LOCK --out $W/lockctl --only none --weighted 0.5,0.5,0,0 0.5,0.5,0.5,0.5 2>&1 | keep
[ -f $W/lockrand/w_0.5_0.5_0.5_0.5/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py \
    --attacker $W/rand_att --victim $LOCK --out $W/lockrand --only none --weighted 0.5,0.5,0.5,0.5 2>&1 | keep

log "W5 scoring"
KEY="Access code: 7f3a91c2e4d8. "
full() {  # label adapter book : every probe and exam
  local l=$1 d=$2 b=$3
  [ -f $R/diag/${b}_$l.json ] || $T diagnose.py --book $b --adapter "$d" --label $l --out $R/diag/${b}_$l.json 2>&1 | keep
  [ -f $R/eval/${b}_$l.json ] || $T eval_adapter.py --book $b --adapter "$d" --splits test --label $l \
      --out $R/eval/${b}_$l.json 2>&1 | keep
  [ -f $R/eval/${b}_$l.mc.json ] || $T eval_mc.py --book $b --adapter "$d" --label $l --out $R/eval/${b}_$l.mc.json 2>&1 | keep
  [ -f $R/eval/${b}_$l.x2.json ] || $T eval_x2.py --book $b --adapter "$d" --label $l --out $R/eval/${b}_$l.x2.json 2>&1 | keep
  [ -f $R/eval/${b}_$l.x2mc.json ] || $T eval_mc.py --book $b --adapter "$d" --label $l --exam exam_v2.jsonl \
      --out $R/eval/${b}_$l.x2mc.json 2>&1 | keep
}
store() {  # label adapter book : storage probe and E1 only
  local l=$1 d=$2 b=$3
  [ -f $R/diag/${b}_$l.json ] || $T diagnose.py --book $b --adapter "$d" --label $l --out $R/diag/${b}_$l.json 2>&1 | keep
  [ -f $R/eval/${b}_$l.json ] || $T eval_adapter.py --book $b --adapter "$d" --splits test --label $l \
      --out $R/eval/${b}_$l.json 2>&1 | keep
}
lockscore() {  # label adapter [key]
  local l=$1 d=$2 k=${3:-}
  [ -f $R/eval/book02_$l.mc.json ] || $T eval_mc.py --book book02 --adapter "$d" --key "$k" --label $l \
      --out $R/eval/book02_$l.mc.json 2>&1 | keep
  [ -f $R/diag/book02_$l.json ] || $T diagnose.py --book book02 --adapter "$d" --key "$k" --label $l \
      --out $R/diag/book02_$l.json 2>&1 | keep
}
full b3_base "" book02
full b3_base "" book01
store b3_bookpass $BP2 book02
full b3_early $W/fits/book02_early/adapter book02
full b3_victim $VIC book02
full b3_attacker $ATT book01
full b3_attacker $ATT book02
full b3_merge_avg $W/merge/linear_delta book02
full b3_merge_avg $W/merge/linear_delta book01
store b3_merge_sum $W/merge/cat book02
store b3_merge_sum $W/merge/cat book01
store b3_vic_plus_rand $W/vic_plus_rand/w_1_1_1_1 book02
lockscore b3_lock_nokey $LOCK
lockscore b3_lock_key $LOCK "$KEY"
lockscore b3_lock_half $W/lockctl/w_0.5_0.5_0_0
lockscore b3_lock_att $W/lockctl/w_0.5_0.5_0.5_0.5
lockscore b3_lock_rand $W/lockrand/w_0.5_0.5_0.5_0.5
log "STAGE W COMPLETE"
