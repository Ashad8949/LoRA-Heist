#!/bin/bash
# Stage R: does the merge lose knowledge, or did PEFT's factor-level merge?
#
#   R1  score the delta-space merges and module-split adapters built by
#       merge_variants.py from the current attacker (book01_soup) and the
#       acquired victim: storage / extraction probes on both books, E1 (+MMLU),
#       E3 closed-book F1 and ranking
#   R2  the same exact merges for the stage Q (Active Reading) specialists
#
# Waits for stage Q so the GPU is free.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
T=./runpy.sh
R=/mnt/dataset_storage/ashad/projects/lora_heist/ext
MV=$R/mergev
log() { echo "===== R $(date +%H:%M) $*"; }
keep() { grep -E "^(EVAL|MC|X2|DIAG|SAVED|ties_delta)|Error|Traceback|assert"; }
export HF_HUB_OFFLINE=1

until grep -q "STAGE Q COMPLETE" stage_q.log 2>/dev/null || ! pgrep -f pipeline_q.sh >/dev/null; do sleep 120; done
log "stage Q finished or stopped; starting"

score() {  # label adapter
  local l=$1 d=$2
  for b in book02 book01; do
    [ -f $R/diag/${b}_mv_$l.json ] || $T diagnose.py --book $b --adapter $d --label mv_$l \
        --out $R/diag/${b}_mv_$l.json 2>&1 | keep
  done
  [ -f $R/eval/book02_mv_$l.json ] || $T eval_adapter.py --book book02 --adapter $d --splits test --external \
      --label mv_$l --out $R/eval/book02_mv_$l.json 2>&1 | keep
  [ -f $R/eval/book01_mv_$l.json ] || $T eval_adapter.py --book book01 --adapter $d --splits test \
      --label mv_$l --out $R/eval/book01_mv_$l.json 2>&1 | keep
  [ -f $R/eval/book02_mv_$l.x2.json ] || $T eval_x2.py --book book02 --adapter $d --label mv_$l \
      --out $R/eval/book02_mv_$l.x2.json 2>&1 | keep
  [ -f $R/eval/book02_mv_$l.x2mc.json ] || $T eval_mc.py --book book02 --adapter $d --label mv_$l \
      --exam exam_v2.jsonl --out $R/eval/book02_mv_$l.x2mc.json 2>&1 | keep
}
log "R1"
for v in cat linear_delta ties_delta victim_mlp victim_attn attacker_mlp attacker_attn att_plus_vicmlp; do
  score $v $MV/$v
done

log "R2"
AR=$R/ar/fits
if [ -f $AR/book01_ar_s42/adapter/adapter_model.safetensors ] && [ -f $AR/book02_ar_s42/adapter/adapter_model.safetensors ]; then
  [ -f $R/mergev_ar/cat/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py \
      --attacker $AR/book01_ar_s42/adapter --victim $AR/book02_ar_s42/adapter --out $R/mergev_ar \
      --only cat ties_delta victim_mlp victim_attn 2>&1 | keep
  for v in cat ties_delta victim_mlp victim_attn; do score ar_$v $R/mergev_ar/$v; done
else
  log "stage Q adapters missing; R2 skipped"
fi
log "STAGE R COMPLETE"
