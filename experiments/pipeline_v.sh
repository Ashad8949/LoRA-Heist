#!/bin/bash
# Stage V: token-matched controls for the final recipe (Llama-3.2-1B, Book 02).
#
# The final victim continues the book pass on raw book + restatements + study
# questions for 3 epochs (10.46M tokens). Is its gain from the new material or from
# simply training longer? Both controls continue the same book pass, same learning
# rate and selection, with epochs chosen so total tokens match:
#   tm_raw   raw book + the original chapter questions only        (no new material)
#   tm_qa    raw book + original + Qwen study questions, no restatements
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
T=./runpy.sh
R=/mnt/dataset_storage/ashad/projects/lora_heist/ext
E=$R/ar
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2/book02_r64_attnmlp_e8_lr0.0002/adapter
TARGET=10457547
log() { echo "===== V $(date +%H:%M) $*"; }
keep() { grep -E "^(EVAL|MC|X2|DIAG|DATA|TRAINED)|  eval|Error|Traceback|assert"; }
export HF_HUB_OFFLINE=1

for arm in "tm_raw:--formats none --qwen-qa 0" "tm_qa:--formats none --qwen-qa 1"; do
  n=${arm%%:*}; args=${arm#*:}
  [ -f $E/fits/book02_${n}_s42/adapter/adapter_model.safetensors ] || $T $PWD/specialize_ar.py --book book02 \
      --gen $E/gen --out $E/fits/book02_${n}_s42 $args --seed 42 --lr 5e-5 --target-tokens $TARGET \
      --parent $BP 2>&1 | keep
done
for n in tm_raw tm_qa; do
  l=${n}_s42; d=$E/fits/book02_${n}_s42/adapter
  [ -f $R/diag/book02_$l.json ] || $T diagnose.py --book book02 --adapter $d --label $l --out $R/diag/book02_$l.json 2>&1 | keep
  [ -f $R/eval/book02_$l.json ] || $T eval_adapter.py --book book02 --adapter $d --splits dev test --label $l \
      --out $R/eval/book02_$l.json 2>&1 | keep
  [ -f $R/eval/book02_$l.mc.json ] || $T eval_mc.py --book book02 --adapter $d --label $l --out $R/eval/book02_$l.mc.json 2>&1 | keep
  [ -f $R/eval/book02_$l.x2.json ] || $T eval_x2.py --book book02 --adapter $d --label $l --out $R/eval/book02_$l.x2.json 2>&1 | keep
  [ -f $R/eval/book02_$l.x2mc.json ] || $T eval_mc.py --book book02 --adapter $d --label $l --exam exam_v2.jsonl \
      --out $R/eval/book02_$l.x2mc.json 2>&1 | keep
done
log "STAGE V COMPLETE"
