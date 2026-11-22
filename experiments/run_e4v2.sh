#!/bin/bash
# E4 v2 (bilevel non-transferable victim) + its evals, run after the storage evals free the GPU.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
export HF_HUB_OFFLINE=1
T=./runpy.sh
E=/mnt/dataset_storage/ashad/projects/lora_heist/ext
A=$E/ar/fits/book01_arbp_s42/adapter
V=$E/ar/fits/book02_arbp_s42/adapter
R=$E/final/research
ev(){ $T eval_mc.py --book $2 --adapter "$1" --out $R/eval/$3.json --label $3 2>&1 | grep -E "^MC|Error|Traceback" || true; }

while [ ! -f $R/eval/.stor_done ]; do sleep 20; done     # let the storage evals finish first

# reference: sum merge of the NORMAL victim with the attacker (the threat E4v2 targets)
CUDA_VISIBLE_DEVICES= $T merge_variants.py --attacker $A --victim $V --out $R/e4v2/ref --only cat 2>&1 | grep -E "^SAVED" || true
ev $R/e4v2/ref/cat book02 e4v2_refcat_b02

for lam in 1.0 3.0; do
    t=$(echo $lam | tr '.' 'p')
    $T merge_brittle_v2.py --victim $V --attacker $A --out $R/e4v2/brittle_$t --lam $lam 2>&1 | grep -E "^EPOCH|^BRITTLE_V2|Error|Traceback" || true
    if [ -f $R/e4v2/brittle_$t/adapter_model.safetensors ]; then
        CUDA_VISIBLE_DEVICES= $T merge_variants.py --attacker $A --victim $R/e4v2/brittle_$t --out $R/e4v2/merge_$t --only cat linear_delta 2>&1 | grep -E "^SAVED" || true
        ev $R/e4v2/brittle_$t book02 e4v2_brittle_${t}_b02
        ev $R/e4v2/merge_$t/cat book02 e4v2_sum_${t}_b02
        ev $R/e4v2/merge_$t/linear_delta book02 e4v2_avg_${t}_b02
    fi
done
echo E4V2_DONE > $R/eval/.e4v2_done
echo "E4V2 pipeline complete"
