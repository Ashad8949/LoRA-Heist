#!/bin/bash
# Counter-attack: the thief has the stolen v3 adapter (works standalone 62.6).
# They query it to generate Book-02 Q-A, then (a) distill into their attacker and
# (b) refine the degraded sum-merge, trying to recover the fused knowledge.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
export HF_HUB_OFFLINE=1
T=./runpy.sh
E=/mnt/dataset_storage/ashad/projects/lora_heist/ext
A=$E/ar/fits/book01_arbp_s42/adapter
R=$E/final/research
V3=$R/e4v3/brittle_1p0          # the stolen, non-transferable adapter (works alone)
C=$R/counter
ev(){ $T eval_mc.py --book $2 --adapter "$1" --out $R/eval/$3.json --label $3 2>&1 | grep -E "^MC|Error" || true; }
mkdir -p $C
# reuse the E3 question bank (general psychotherapy Qs the thief could write)
cp -n $R/e3/questions.jsonl $C/questions.jsonl 2>/dev/null || true

# (a) distill the standalone stolen adapter into the attacker (query-stealing with direct access)
$T query_steal.py --victim $V3 --attacker $A --out $C --target 2030 --budgets 2000 2>&1 | grep -E "^questions|answered|TRAINED|have|Error" || true
[ -f $C/attacker_q2000/adapter_model.safetensors ] && { ev $C/attacker_q2000 book02 counter_distill_b02; ev $C/attacker_q2000 book01 counter_distill_b01; }

# (b) refine the degraded sum-merge on the same stolen Q-A
if [ -f $R/e4v3/merge_1p0/cat/adapter_model.safetensors ] && [ -f $C/victim_answers.jsonl ]; then
    $T refine_merge.py --merge $R/e4v3/merge_1p0/cat --pairs $C/victim_answers.jsonl --out $C/refined --budget 2000 2>&1 | grep -E "^REFINED|step|Error|Traceback" || true
    [ -f $C/refined/adapter_model.safetensors ] && { ev $C/refined book02 counter_refine_b02; ev $C/refined book01 counter_refine_b01; }
fi
echo COUNTER_DONE > $R/eval/.counter_done
echo "counter-attack complete"
