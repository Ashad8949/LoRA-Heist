#!/bin/bash
# E1 re-run on the storage (cloze) metric, where the merge has headroom.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
export HF_HUB_OFFLINE=1
T=./runpy.sh
E=/mnt/dataset_storage/ashad/projects/lora_heist/ext
V=$E/ar/fits/book02_arbp_s42/adapter
R=$E/final/research
mkdir -p $R/eval
dg(){ $T diagnose.py --book book02 --adapter "$1" --out $R/eval/$2.json --label $2 2>&1 | grep -E "cloze|DIAG|Error|Traceback" || true; }
for v in linear_delta dare_0.5 dare_0.7 dare_0.9 orthogonal ties_delta; do
    [ -f $R/e1/$v/adapter_model.safetensors ] && dg $R/e1/$v stor_e1_$v
done
dg $V stor_ref_victim
dg "" stor_ref_base
echo STORAGE_DONE > $R/eval/.stor_done
echo "storage evals complete"
