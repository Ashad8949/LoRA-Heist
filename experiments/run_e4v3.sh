#!/bin/bash
# E4 v3: non-transferable victim trained vs sum+avg, tested vs sum/avg/TIES.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
export HF_HUB_OFFLINE=1
T=./runpy.sh
E=/mnt/dataset_storage/ashad/projects/lora_heist/ext
A=$E/ar/fits/book01_arbp_s42/adapter
V=$E/ar/fits/book02_arbp_s42/adapter
R=$E/final/research
ev(){ $T eval_mc.py --book book02 --adapter "$1" --out $R/eval/$2.json --label $2 2>&1 | grep -E "^MC|Error|Traceback" || true; }

for lam in 1.0 2.0; do
    t=$(echo $lam | tr '.' 'p')
    $T merge_brittle_v3.py --victim $V --attacker $A --out $R/e4v3/brittle_$t --lam $lam 2>&1 | grep -E "^EPOCH|^BRITTLE_V3|Error|Traceback" || true
    if [ -f $R/e4v3/brittle_$t/adapter_model.safetensors ]; then
        CUDA_VISIBLE_DEVICES= $T merge_variants.py --attacker $A --victim $R/e4v3/brittle_$t --out $R/e4v3/merge_$t --only cat linear_delta ties_delta 2>&1 | grep -E "^SAVED" || true
        ev $R/e4v3/brittle_$t          e4v3_brittle_${t}
        ev $R/e4v3/merge_$t/cat          e4v3_sum_${t}
        ev $R/e4v3/merge_$t/linear_delta e4v3_avg_${t}
        ev $R/e4v3/merge_$t/ties_delta   e4v3_ties_${t}
    fi
done
echo E4V3_DONE > $R/eval/.e4v3_done
echo "E4v3 pipeline complete"
