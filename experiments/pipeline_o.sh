#!/bin/bash
# Stage O: build and freeze the rebuilt exam, then score every arm on it.
#
# Order matters. The exam is built and hashed before any arm is scored on it,
# and it never touches training: the QA-first arms of stage N are already
# trained when this starts. The 14B question writer needs the GPU to itself,
# so this waits for stage N to finish.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
M=/mnt/dataset_storage/ashad/projects/lora_heist/hf_models/Qwen2.5-14B-Instruct
DL=/mnt/dataset_storage/ashad/projects/lora_heist/hf_models/download.log
T=./runpy.sh

until grep -q DOWNLOADED "$DL" 2>/dev/null; do
  grep -qE "Traceback|Error" "$DL" 2>/dev/null && { echo "DOWNLOAD FAILED"; exit 1; }
  sleep 60
done
n=$(ls $M/*.safetensors | wc -l); echo "===== O model present: $n weight shards"
until grep -q "STAGE N COMPLETE" stage_n.log; do sleep 60; done
echo "===== O stage N finished"

if [ ! -f exam_v2_receipt.json ]; then
  echo "===== O smoke test, 2 pages per book"
  $T exam_v2.py --model $M --max-pages 2 --out exam_v2_smoke.jsonl 2>&1 | grep -vE "tokenizer class|Loading checkpoint" | tail -25
  [ -s exam_v2_smoke.jsonl ] || { echo "SMOKE FAILED"; exit 1; }
  echo "===== O building the rebuilt exam"
  $T exam_v2.py --model $M 2>&1 | grep -vE "tokenizer class|Loading checkpoint" | tail -40
  [ -f exam_v2_receipt.json ] || { echo "EXAM BUILD FAILED"; exit 1; }
fi
echo "===== O exam frozen: $(python3 -c 'import json;print(json.load(open("exam_v2_receipt.json"))["sha256"])')"

B2=fits_final2; C2=fits_ctrl2; S2=book02_r64_attnmlp_e16_lr0.0002
B1=fits_final;  S1=book01_r64_attnmlp_e8_lr0.0002
declare -A A=(
  [book02:base]=""
  [book02:control_pure]="$C2/book02_fresh_42_e3_lr0.0001_w0.06_rp0_v5_$S2/adapter"
  [book02:control_matched]="$C2/book02_fresh_42_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
  [book02:full_seed17]="$B2/book02_full_17_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
  [book02:full_seed42]="$B2/book02_full_42_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
  [book02:full_seed73]="$B2/book02_full_73_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
  [book01:base]=""
  [book01:control_pure]="$(ls -d fits_pit1/book01_fresh_42_e3_*rp0_*/adapter 2>/dev/null | head -1)"
  [book01:control_matched]="$B1/book01_fresh_42_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
  [book01:full_seed17]="$B1/book01_full_17_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
  [book01:full_seed42]="$B1/book01_full_42_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
  [book01:full_seed73]="$B1/book01_full_73_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
)
for b in book01 book02; do
  for s in 17 42 73; do
    d=$(ls -d fits_pit2/${b}_full_${s}_*/adapter 2>/dev/null | head -1)
    [ -n "$d" ] && A[$b:pit_seed$s]="$d"
  done
done

mkdir -p x2
for key in $(printf '%s\n' "${!A[@]}" | sort); do
  b=${key%%:*}; l=${key#*:}; d=${A[$key]}
  [ -f x2/${b}_${l}.json ] || $T eval_x2.py --book $b --adapter "$d" --label $l --out x2/${b}_${l}.json \
      2>&1 | grep -E "^X2|Error|Traceback"
  [ -f x2/${b}_${l}.mc.json ] || $T eval_mc.py --book $b --adapter "$d" --label $l --exam exam_v2.jsonl \
      --out x2/${b}_${l}.mc.json 2>&1 | grep -E "^MC|Error|Traceback"
done

for b in book01 book02; do
  labels=(control_matched base control_pure full_seed17 full_seed42 full_seed73 pit_seed17 pit_seed42 pit_seed73)
  for metric in f1 em mc4 mc_pool mrr_pool; do
    args=()
    for l in "${labels[@]}"; do
      f=x2/${b}_${l}.json; [ "${metric:0:2}" = "mc" ] || [ "$metric" = mrr_pool ] && f=x2/${b}_${l}.mc.json
      [ -f "$f" ] && args+=("$l" "$f")
    done
    echo "===== O $b $metric"
    CMP_TAG=x2 $T compare_mc.py $b $metric "${args[@]}" || echo "COMPARE FAILED $b $metric"
  done
  sargs=()
  for l in "${labels[@]}"; do [ -f x2/${b}_${l}.items.jsonl ] && sargs+=("$l" x2/${b}_${l}.items.jsonl); done
  $T split_novel.py $b x2/${b}_base.items.jsonl "${sargs[@]}" || echo "SPLIT FAILED $b"
done
echo "===== STAGE O COMPLETE"
