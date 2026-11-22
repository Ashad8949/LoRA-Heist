#!/bin/bash
# Stage Q: Active Reading specialists (stronger victim and attacker).
#
#   Q1  Qwen-14B writes fact lists + paraphrases of every page and study questions
#       on train pages (Book 02 first, then Book 01)
#   Q2  Book 02 victim: full recipe, seed 42
#   Q3  Book 02 ablations: half the test pages rewritten (page-level causal test);
#       Qwen questions only (no restatements)
#   Q4  Book 01 attacker: full recipe, seed 42
#   Q5  score every new adapter on E1 (+MMLU), E2, E3 and the probes
#   Q6  TIES-merge the new attacker and victim, score the merge
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
T=./runpy.sh
E=/mnt/dataset_storage/ashad/projects/lora_heist/ext/ar
R=/mnt/dataset_storage/ashad/projects/lora_heist/ext
mkdir -p $E $R/eval $R/diag
log() { echo "===== Q $(date +%H:%M) $*"; }
keep() { grep -E "^(EVAL|MC|X2|DIAG|DATA|TRAINED|SAVED|GENERATED|PAGES|to do|  eval|  start)|  [0-9]+/[0-9]+ [0-9]+ tok/s|Error|Traceback|assert"; }
export HF_HUB_OFFLINE=1

log "Q1 generation"
for b in book02 book01; do
  $T $PWD/ar_generate.py --pages $E/pages.jsonl --out $E/gen --books $b --formats qa facts paraphrase \
      --batch 36 2>&1 | keep
done
n=$(wc -l < $E/gen/generated.jsonl); log "generated rows: $n"
[ "$n" -gt 1000 ] || { log "GENERATION FAILED"; exit 1; }

FM="facts paraphrase"
tr() {  # name book [extra args]
  local n=$1 b=$2; shift 2
  [ -f $E/fits/$n/adapter/adapter_model.safetensors ] || $T $PWD/specialize_ar.py --book $b --gen $E/gen \
      --out $E/fits/$n --formats $FM "$@" 2>&1 | keep
}
log "Q2 victim";    tr book02_ar_s42 book02 --seed 42
log "Q4 attacker";  tr book01_ar_s42 book01 --seed 42
log "Q3 ablations"
tr book02_ar_half_s42 book02 --seed 42 --test-rewrite half
tr book02_qaonly_s42 book02 --seed 42 --formats none

score() {  # label adapter book
  local l=$1 d=$2 b=$3
  [ -f $R/eval/${b}_$l.json ] || $T eval_adapter.py --book $b --adapter "$d" --splits dev test --external \
      --label $l --out $R/eval/${b}_$l.json 2>&1 | keep
  [ -f $R/eval/${b}_$l.mc.json ] || $T eval_mc.py --book $b --adapter "$d" --label $l \
      --out $R/eval/${b}_$l.mc.json 2>&1 | keep
  [ -f $R/eval/${b}_$l.x2mc.json ] || $T eval_mc.py --book $b --adapter "$d" --label $l \
      --exam exam_v2.jsonl --out $R/eval/${b}_$l.x2mc.json 2>&1 | keep
  [ -f $R/eval/${b}_$l.x2.json ] || $T eval_x2.py --book $b --adapter "$d" --label $l \
      --out $R/eval/${b}_$l.x2.json 2>&1 | keep
  [ -f $R/diag/${b}_$l.json ] || $T diagnose.py --book $b --adapter "$d" --label $l \
      --out $R/diag/${b}_$l.json 2>&1 | keep
}
log "Q5 scoring"
score ar_s42 $E/fits/book02_ar_s42/adapter book02
score ar_s42 $E/fits/book01_ar_s42/adapter book01
score ar_half_s42 $E/fits/book02_ar_half_s42/adapter book02
score qaonly_s42 $E/fits/book02_qaonly_s42/adapter book02
score base "" book02
score base "" book01

log "Q6 merge"
[ -f $E/merge_ties/merged/adapter_config.json ] || $T save_merged_v2.py --attacker $E/fits/book01_ar_s42/adapter \
    --acquired $E/fits/book02_ar_s42/adapter --combination ties --out $E/merge_ties 2>&1 | keep
score ar_ties $E/merge_ties/merged book02
score ar_ties $E/merge_ties/merged book01
log "STAGE Q COMPLETE"
