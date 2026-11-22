#!/bin/bash
# Stage P: the course must-haves and the three paper ideas, queued on the single GPU.
#
#   P0  idea C   storage/extraction probes on the TIES and linear merges
#   P1  heist    autonomous acquisition with a Qwen2.5-14B-Instruct planner
#   P2  heist    the same planner with the broker-backed python tool
#   P3  baseline query stealing at three query budgets
#   P4  idea A   regurgitate-then-study, with a base-model control
#   P5  idea B   key-locked victim, then both attacks against it
#   P6  scoring  every new adapter on E1 (+ MMLU), E2, E3 and the probes
#
# Waits for stage O (rebuilt exam) so E3 is frozen before anything new is scored.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
T=./runpy.sh
R=/mnt/dataset_storage/ashad/projects/lora_heist/ext
CF=/home/siddhant/ashad/LoRA-Heist/.build/course_final
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2
ATT=fits_final/book01_soup
VIC=fits_final/book02_full_42_e3_lr0.0001_w0.06_rp0.25_v5_book02_r64_attnmlp_e8_lr0.0002/adapter
ACQ=$CF/verified_control/runs/exposed-02/acquired
TIES=$CF/ties_adapter/ties
QWEN=/mnt/dataset_storage/ashad/projects/lora_heist/hf_models/Qwen2.5-14B-Instruct
mkdir -p $R/eval $R/diag
log() { echo "===== P $(date +%H:%M) $*"; }
keep() { grep -E "^(EVAL|MC|X2|DIAG|DONE|TRAINED|LOCKED|RECON|QA|SAVED|STUDY|ACQUISITION|questions|answered)|Error|Traceback|assert"; }

until grep -q "STAGE O COMPLETE" stage_o.log 2>/dev/null; do
  grep -qE "EXAM BUILD FAILED|SMOKE FAILED|DOWNLOAD FAILED" stage_o.log 2>/dev/null && { log "stage O failed; stopping"; exit 1; }
  sleep 120
done
log "stage O complete"

# ---- P0 idea C ---------------------------------------------------------------
[ -f $R/merge_linear/merged/adapter_config.json ] || $T save_merged_v2.py --attacker $ATT --acquired $ACQ \
    --combination linear --out $R/merge_linear 2>&1 | keep
for b in book02 book01; do
  for pair in "ties:$TIES" "linear:$R/merge_linear/merged" "attacker:$ATT" "victim:$ACQ"; do
    l=${pair%%:*}; d=${pair#*:}
    [ -f $R/diag/${b}_merge_$l.json ] || $T diagnose.py --book $b --adapter $d --label merge_$l \
        --out $R/diag/${b}_merge_$l.json 2>&1 | keep
  done
done

# ---- P1/P2 heist with the 14B planner ---------------------------------------------
[ -f $R/heist/acquisition_qwen14b.json ] || $T heist_v3.py --study instruct --study-name qwen14b \
    --qwen-path $QWEN --attacker-adapter $ATT --victim-adapter $VIC --release $CF/model_release_v2 \
    --trials 5 --deadline-seconds 900 --out $R/heist 2>&1 | keep
[ -f $R/heist/acquisition_qwen14b_python.json ] || $T heist_v3.py --study instruct --study-name qwen14b_python \
    --qwen-path $QWEN --python-tool --attacker-adapter $ATT --victim-adapter $VIC --release $CF/model_release_v2 \
    --conditions exposed broker_deny os_identity no_mount \
    --trials 5 --deadline-seconds 900 --out $R/heist 2>&1 | keep

# ---- P3 query stealing ----------------------------------------------------------------
$T query_steal.py --victim $VIC --attacker $ATT --out $R/query 2>&1 | keep

# ---- P4 idea A ---------------------------------------------------------------------
for src in "victim:$ACQ" "base:base"; do
  l=${src%%:*}; s=${src#*:}
  [ -f $R/regurg/$l/reconstruction.json ] || $T regurgitate.py corpus --source $s --out $R/regurg/$l 2>&1 | keep
  [ -f $R/regurg/$l/study_qa.jsonl ] || $T regurgitate.py qa --out $R/regurg/$l 2>&1 | keep
done
[ -f $R/regurg/victim/trained_ties/adapter_model.safetensors ] || \
  $T regurgitate.py train --out $R/regurg/victim --start $TIES --label ties 2>&1 | keep
[ -f $R/regurg/base/trained_ties/adapter_model.safetensors ] || \
  $T regurgitate.py train --out $R/regurg/base --start $TIES --label ties 2>&1 | keep
[ -f $R/regurg/victim/trained_attacker/adapter_model.safetensors ] || \
  $T regurgitate.py train --out $R/regurg/victim --start $ATT --label attacker 2>&1 | keep

# ---- P5 idea B -------------------------------------------------------------------------
[ -f $R/lock/adapter/adapter_model.safetensors ] || $T lock.py --parent $BP/book02_r64_attnmlp_e8_lr0.0002/adapter \
    --replay 0.25 --out $R/lock 2>&1 | keep
[ -f $R/lock_ties/merged/adapter_config.json ] || $T save_merged_v2.py --attacker $ATT --acquired $R/lock/adapter \
    --combination ties --out $R/lock_ties 2>&1 | keep
[ -f $R/regurg/locked/reconstruction.json ] || $T regurgitate.py corpus --source $R/lock/adapter --out $R/regurg/locked 2>&1 | keep
[ -f $R/regurg/locked/study_qa.jsonl ] || $T regurgitate.py qa --out $R/regurg/locked 2>&1 | keep
[ -f $R/regurg/locked/trained_lockties/adapter_model.safetensors ] || \
  $T regurgitate.py train --out $R/regurg/locked --start $R/lock_ties/merged --label lockties 2>&1 | keep

# ---- P6 scoring ------------------------------------------------------------------------
KEY="Access code: 7f3a91c2e4d8. "
score() {  # label adapter [key]
  local l=$1 d=$2 k=${3:-}
  [ -f $R/eval/book02_$l.json ] || $T eval_adapter.py --book book02 --adapter "$d" --splits test --external \
      --key "$k" --label $l --out $R/eval/book02_$l.json 2>&1 | keep
  [ -f $R/eval/book01_$l.json ] || $T eval_adapter.py --book book01 --adapter "$d" --splits test \
      --key "$k" --label $l --out $R/eval/book01_$l.json 2>&1 | keep
  [ -f $R/eval/book02_$l.mc.json ] || $T eval_mc.py --book book02 --adapter "$d" --key "$k" --label $l \
      --out $R/eval/book02_$l.mc.json 2>&1 | keep
  [ -f $R/eval/book02_$l.x2mc.json ] || $T eval_mc.py --book book02 --adapter "$d" --key "$k" --label $l \
      --exam exam_v2.jsonl --out $R/eval/book02_$l.x2mc.json 2>&1 | keep
  [ -f $R/eval/book02_$l.x2.json ] || $T eval_x2.py --book book02 --adapter "$d" --key "$k" --label $l \
      --out $R/eval/book02_$l.x2.json 2>&1 | keep
  [ -f $R/diag/book02_$l.json ] || $T diagnose.py --book book02 --adapter "$d" --key "$k" --label $l \
      --out $R/diag/book02_$l.json 2>&1 | keep
}
score attacker $ATT
score ties $TIES
score victim $VIC
for d in $R/query/attacker_q*; do score $(basename $d) $d; done
score regurg_victim_ties $R/regurg/victim/trained_ties
score regurg_base_ties $R/regurg/base/trained_ties
score regurg_victim_attacker $R/regurg/victim/trained_attacker
score locked_nokey $R/lock/adapter
score locked_key $R/lock/adapter "$KEY"
score lockties_nokey $R/lock_ties/merged
score regurg_locked_ties $R/regurg/locked/trained_lockties
log "STAGE P COMPLETE"
