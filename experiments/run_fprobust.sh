#!/bin/bash
# Fingerprint robustness: can the thief wash out the owner's secret by fine-tuning?
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
export HF_HUB_OFFLINE=1
T=./runpy.sh
E=/mnt/dataset_storage/ashad/projects/lora_heist/ext
R=$E/final/research
PAIRS=$R/e3/victim_answers.jsonl        # 2030 unrelated psychotherapy QA (the thief's own data)
fpt(){ $T fingerprint_test.py --adapter "$1" --label "$2" --out $R/e2/test_$2.json 2>&1 | grep -E "^FPTEST|Error" || true; }

# (a) thief fine-tunes the stolen+TIES-merged model on their own clean QA
$T refine_merge.py --merge $R/e2/merge/ties_delta --pairs $PAIRS --out $R/e2/refined_mergeties --budget 2000 2>&1 | grep -E "^REFINED|step|Error" || true
[ -f $R/e2/refined_mergeties/adapter_model.safetensors ] && fpt $R/e2/refined_mergeties refined_mergeties

# (b) thief fine-tunes the stolen fingerprinted adapter directly on clean QA
$T refine_merge.py --merge $R/e2/fp_victim --pairs $PAIRS --out $R/e2/refined_fp --budget 2000 2>&1 | grep -E "^REFINED|step|Error" || true
[ -f $R/e2/refined_fp/adapter_model.safetensors ] && fpt $R/e2/refined_fp refined_fp

echo FPROBUST_DONE > $R/eval/.fprobust_done
echo "fingerprint robustness complete"
