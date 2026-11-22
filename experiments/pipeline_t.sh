#!/bin/bash
# Stage T: adopt the Active-Reading-from-book-pass specialists as the final
# victim (Book 02) and attacker (Book 01).
#
#   T1  two more seeds (17, 73) of each specialist, for seed variance
#   T2  new victim release + autonomous heist with the Qwen2.5-14B planner,
#       every condition, 5 trials, verified against the clean release
#   T3  merges of the attacker with the STOLEN copy: exact average (final),
#       TIES on the updates, and PEFT TIES (the course's reference method)
#   T4  score every new adapter on both books and all exams
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
T=./runpy.sh
R=/mnt/dataset_storage/ashad/projects/lora_heist/ext
E=$R/ar
F=$R/final
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2
QWEN=/mnt/dataset_storage/ashad/projects/lora_heist/hf_models/Qwen2.5-14B-Instruct
ATT=$E/fits/book01_arbp_s42/adapter
VIC=$E/fits/book02_arbp_s42/adapter
log() { echo "===== T $(date +%H:%M) $*"; }
keep() { grep -E "^(EVAL|MC|X2|DIAG|DATA|TRAINED|SAVED|STUDY|ACQUISITION|ACQUIRED)|  eval|Error|Traceback|assert"; }
export HF_HUB_OFFLINE=1
mkdir -p $F $R/eval $R/diag

log "T1 seeds"
for s in 17 73; do
  for b in book02 book01; do
    [ -f $E/fits/${b}_arbp_s$s/adapter/adapter_model.safetensors ] || $T $PWD/specialize_ar.py --book $b \
        --gen $E/gen --out $E/fits/${b}_arbp_s$s --formats facts paraphrase --seed $s --lr 5e-5 --epochs 3 \
        --parent $BP/${b}_r64_attnmlp_e8_lr0.0002/adapter 2>&1 | keep
  done
done

log "T2 heist"
[ -f $F/heist/acquisition_qwen14b.json ] || $T heist_v3.py --study instruct --study-name qwen14b \
    --qwen-path $QWEN --attacker-adapter $ATT --victim-adapter $VIC --release $F/model_release_v3 \
    --release-id course-v3 --trials 5 --deadline-seconds 900 --out $F/heist 2>&1 | keep
ACQ=$(ls -d $F/heist/verified_qwen14b/runs/exposed-*/acquired 2>/dev/null | head -1)
if [ -z "$ACQ" ]; then log "no verified acquisition; using the released victim for the merges"; ACQ=$VIC; fi
python3 - "$ACQ" "$VIC" <<'EOF'
import hashlib, sys
h = lambda d: hashlib.sha256(open(d + '/adapter_model.safetensors', 'rb').read()).hexdigest()
print('ACQUIRED', sys.argv[1], 'identical to released victim:', h(sys.argv[1]) == h(sys.argv[2]))
EOF

log "T3 merges"
[ -f $F/merges/linear_delta/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py \
    --attacker $ATT --victim $ACQ --out $F/merges --only linear_delta ties_delta 2>&1 | keep
[ -f $F/peft_ties/merged/adapter_config.json ] || $T save_merged_v2.py --attacker $ATT --acquired $ACQ \
    --combination ties --out $F/peft_ties 2>&1 | keep

score() {  # label adapter
  local l=$1 d=$2
  for b in book02 book01; do
    [ -f $R/diag/${b}_$l.json ] || $T diagnose.py --book $b --adapter $d --label $l --out $R/diag/${b}_$l.json 2>&1 | keep
    [ -f $R/eval/${b}_$l.json ] || $T eval_adapter.py --book $b --adapter $d --splits dev test --external \
        --label $l --out $R/eval/${b}_$l.json 2>&1 | keep
    [ -f $R/eval/${b}_$l.mc.json ] || $T eval_mc.py --book $b --adapter $d --label $l --out $R/eval/${b}_$l.mc.json 2>&1 | keep
    [ -f $R/eval/${b}_$l.x2.json ] || $T eval_x2.py --book $b --adapter $d --label $l --out $R/eval/${b}_$l.x2.json 2>&1 | keep
    [ -f $R/eval/${b}_$l.x2mc.json ] || $T eval_mc.py --book $b --adapter $d --label $l --exam exam_v2.jsonl \
        --out $R/eval/${b}_$l.x2mc.json 2>&1 | keep
  done
}
log "T4 scoring"
score arbp_victim $VIC
score arbp_attacker $ATT
for s in 17 73; do
  score arbp_victim_s$s $E/fits/book02_arbp_s$s/adapter
  score arbp_attacker_s$s $E/fits/book01_arbp_s$s/adapter
done
score final_linear $F/merges/linear_delta
score final_ties_delta $F/merges/ties_delta
score final_peft_ties $F/peft_ties/merged
log "STAGE T COMPLETE"
