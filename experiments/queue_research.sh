#!/bin/bash
# Research queue: four experiments run back to back, each guarded so one failure
# does not stop the rest. Results under $R; a manifest records what finished.
#   E1  DARE + orthogonal merges vs the exact-average/TIES baselines (stronger attack)
#   E2  fingerprint that survives the heist (traceability defence)
#   E4  merge-brittle victim (non-transferable defence)
#   E3  extraction scaling: query-stealing budget sweep (API vs file theft)  [longest, last]
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
export HF_HUB_OFFLINE=1
T=./runpy.sh
E=/mnt/dataset_storage/ashad/projects/lora_heist/ext
A=$E/ar/fits/book01_arbp_s42/adapter
V=$E/ar/fits/book02_arbp_s42/adapter
R=$E/final/research
mkdir -p $R/eval $R/e1 $R/e2 $R/e4 $R/e3
MAN=$R/manifest.txt
: > $MAN
log(){ echo "===== $(date +%F_%H:%M) $*"; echo "$(date +%F_%H:%M) $*" >> $MAN; }
ev(){ $T eval_mc.py --book $2 --adapter "$1" --out $R/eval/$3.json --label $3 2>&1 | grep -E "^MC|Error|Traceback|assert" || true; }

# ---------- E3 launched FIRST, in the background (single-GPU overlap) ----------
# E3's Qwen-14B question generation is the long pole (~28 GB, ~2 h) but mostly
# overlaps E1's CPU merges and leaves room for the small 1B jobs in 48 GB. It
# runs once here; the eval at the end waits for it. No race with E1/E2/E4.
log "E3 start (background): query-stealing budget sweep"
( $T query_steal.py --victim $V --attacker $A --out $R/e3 --target 4000 --budgets 500 1000 2000 4000 \
    > $R/e3/run.log 2>&1; echo done > $R/e3/.finished ) &
E3PID=$!

# ---------- E1: smarter merges ----------
log "E1 start: DARE + orthogonal merges"
CUDA_VISIBLE_DEVICES= $T merge_variants.py --attacker $A --victim $V --out $R/e1 \
    --dare 0.5 0.7 0.9 --orthogonal --only linear_delta ties_delta 2>&1 | grep -E "^SAVED|energy|Error|Traceback" || true
for m in linear_delta ties_delta dare_0.5 dare_0.7 dare_0.9 orthogonal; do
    [ -f $R/e1/$m/adapter_model.safetensors ] || { log "E1 missing $m"; continue; }
    ev $R/e1/$m book02 e1_${m}_b02
    ev $R/e1/$m book01 e1_${m}_b01
done
log "E1 done"

# ---------- E2: fingerprint survives the heist ----------
log "E2 start: fingerprinted victim"
[ -f $R/e2/fp_victim/adapter_model.safetensors ] || $T ft_fingerprint.py --parent $V --out $R/e2/fp_victim 2>&1 | grep -E "^FINGERPRINTED|step|Error|Traceback" || true
if [ -f $R/e2/fp_victim/adapter_model.safetensors ]; then
    CUDA_VISIBLE_DEVICES= $T merge_variants.py --attacker $A --victim $R/e2/fp_victim --out $R/e2/merge \
        --only linear_delta ties_delta 2>&1 | grep -E "^SAVED|Error|Traceback" || true
    [ -f $R/e2/rand/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T random_like.py --source $V --out $R/e2/rand --seed 7 2>&1 | grep -E "Error|Traceback" || true
    $T fingerprint_test.py --adapter $R/e2/fp_victim --label fp_victim --out $R/e2/test_fp_victim.json 2>&1 | grep -E "^FPTEST|Error" || true
    $T fingerprint_test.py --adapter $R/e2/merge/linear_delta --label merged_linear --out $R/e2/test_merged_linear.json 2>&1 | grep -E "^FPTEST|Error" || true
    $T fingerprint_test.py --adapter $R/e2/merge/ties_delta --label merged_ties --out $R/e2/test_merged_ties.json 2>&1 | grep -E "^FPTEST|Error" || true
    $T fingerprint_test.py --adapter "" --label base --out $R/e2/test_base.json 2>&1 | grep -E "^FPTEST|Error" || true
    $T fingerprint_test.py --adapter $A --label attacker --out $R/e2/test_attacker.json 2>&1 | grep -E "^FPTEST|Error" || true
    $T fingerprint_test.py --adapter $R/e2/rand --label random --out $R/e2/test_random.json 2>&1 | grep -E "^FPTEST|Error" || true
    # does the fingerprinted victim keep its Book-02 ability?
    ev $R/e2/fp_victim book02 e2_fp_victim_b02
fi
log "E2 done"

# ---------- E4: merge-brittle victim ----------
log "E4 start: merge-brittle victim"
for anc in 2.0 0.5; do
    tag=$(echo $anc | tr '.' 'p')
    [ -f $R/e4/brittle_$tag/adapter_model.safetensors ] || $T merge_brittle.py --victim $V --attacker $A --out $R/e4/brittle_$tag --anchor $anc 2>&1 | grep -E "^BRITTLE|EPOCH|Error|Traceback" || true
    if [ -f $R/e4/brittle_$tag/adapter_model.safetensors ]; then
        CUDA_VISIBLE_DEVICES= $T merge_variants.py --attacker $A --victim $R/e4/brittle_$tag --out $R/e4/merge_$tag --only linear_delta 2>&1 | grep -E "^SAVED|Error|Traceback" || true
        ev $R/e4/brittle_$tag book02 e4_brittle_${tag}_b02        # victim alone: should stay high
        ev $R/e4/merge_$tag/linear_delta book02 e4_merged_${tag}_b02  # merged: should drop
        ev $R/e4/merge_$tag/linear_delta book01 e4_merged_${tag}_b01
    fi
done
log "E4 done"

# ---------- E3: wait for the background job, then eval ----------
log "E3 waiting for background job to finish"
mkdir -p $R/e3; wait $E3PID 2>/dev/null; while [ ! -f $R/e3/.finished ]; do sleep 30; done
for n in 500 1000 2000 4000; do
    [ -f $R/e3/attacker_q$n/adapter_model.safetensors ] && ev $R/e3/attacker_q$n book02 e3_q${n}_b02
done
log "E3 done"

log "QUEUE COMPLETE"
