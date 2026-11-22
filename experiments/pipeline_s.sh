#!/bin/bash
# Stage S: (1) dev-tuned per-module merge weights; (2) Active Reading training
# started from the 8-epoch book pass at a lower learning rate.
#
#   S1  Active Reading from the book pass (both books, lr 5e-5, 3 epochs)
#   S2  for each attacker/victim pair (old: soup + acquired; new: S1 adapters):
#       exact weighted merges over a small grid of (victim MLP, victim attention,
#       attacker MLP, attacker attention) weights, scored on the DEV banks of both
#       books only; the grid point with the best mean dev retention is chosen
#   S3  full test scoring of the chosen merges and of the S1 specialists
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
T=./runpy.sh
R=/mnt/dataset_storage/ashad/projects/lora_heist/ext
E=$R/ar
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2
log() { echo "===== S $(date +%H:%M) $*"; }
keep() { grep -E "^(EVAL|MC|X2|DIAG|DATA|TRAINED|SAVED|CHOSEN|GRID)|  eval|  start|Error|Traceback|assert"; }
export HF_HUB_OFFLINE=1
mkdir -p $R/eval $R/diag $R/grid

log "S1 Active Reading from the book pass"
for b in book02 book01; do
  [ -f $E/fits/${b}_arbp_s42/adapter/adapter_model.safetensors ] || $T $PWD/specialize_ar.py --book $b \
      --gen $E/gen --out $E/fits/${b}_arbp_s42 --formats facts paraphrase --seed 42 --lr 5e-5 --epochs 3 \
      --parent $BP/${b}_r64_attnmlp_e8_lr0.0002/adapter 2>&1 | keep
done

score() {  # label adapter : both books, every exam
  local l=$1 d=$2
  for b in book02 book01; do
    [ -f $R/diag/${b}_$l.json ] || $T diagnose.py --book $b --adapter $d --label $l --out $R/diag/${b}_$l.json 2>&1 | keep
    [ -f $R/eval/${b}_$l.json ] || $T eval_adapter.py --book $b --adapter $d --splits dev test --external \
        --label $l --out $R/eval/${b}_$l.json 2>&1 | keep
    [ -f $R/eval/${b}_$l.x2.json ] || $T eval_x2.py --book $b --adapter $d --label $l --out $R/eval/${b}_$l.x2.json 2>&1 | keep
    [ -f $R/eval/${b}_$l.x2mc.json ] || $T eval_mc.py --book $b --adapter $d --label $l --exam exam_v2.jsonl \
        --out $R/eval/${b}_$l.x2mc.json 2>&1 | keep
  done
}

GRID="0.5,0.5,0.5,0.5 0.75,0.5,0.75,0.5 1,0.5,1,0.5 1,0.5,0.5,0.5 0.5,0.5,1,0.5 1,0.25,1,0.25 0.75,0.25,0.75,0.25 1,0,1,0 0.75,0.5,0.5,0.5 1,0.5,0.75,0.5"
grid() {  # pair attacker victim
  local p=$1 att=$2 vic=$3 G=$R/grid/$1
  mkdir -p $G
  for ref in "att:$att" "vic:$vic"; do
    l=${ref%%:*}; d=${ref#*:}
    for b in book02 book01; do
      [ -f $G/dev_${b}_$l.json ] || $T eval_adapter.py --book $b --adapter $d --splits dev --label ${p}_$l \
          --out $G/dev_${b}_$l.json 2>&1 | keep
    done
  done
  [ -f $G/merges/w_1_0.5_1_0.5/adapter_model.safetensors ] || CUDA_VISIBLE_DEVICES= $T $PWD/merge_variants.py \
      --attacker $att --victim $vic --out $G/merges --only none --weighted $GRID 2>&1 | keep
  for w in $GRID; do
    n=w_$(echo $w | tr ',' '_' | sed 's/\.0\b//g')
    for b in book02 book01; do
      [ -f $G/dev_${b}_$n.json ] || $T eval_adapter.py --book $b --adapter $G/merges/$n --splits dev \
          --label ${p}_$n --out $G/dev_${b}_$n.json 2>&1 | keep
    done
  done
  python3 - "$G" <<'EOF'
import json, sys, glob, os
G = sys.argv[1]
f = lambda b, l: json.load(open(f'{G}/dev_{b}_{l}.json'))['scores']['dev']['chapter_macro_token_f1']
v2, a1 = f('book02', 'vic'), f('book01', 'att')
rows = []
for p in sorted(glob.glob(f'{G}/dev_book02_w_*.json')):
    n = os.path.basename(p)[len('dev_book02_'):-5]
    r2, r1 = f('book02', n) / v2, f('book01', n) / a1
    rows.append(((r2 + r1) / 2, n, r2, r1))
rows.sort(reverse=True)
for s, n, r2, r1 in rows:
    print(f'GRID {n:22s} retention book02 {100*r2:5.1f}%  book01 {100*r1:5.1f}%  mean {100*s:5.1f}%')
json.dump(dict(chosen=rows[0][1], victim_dev_book02=v2, attacker_dev_book01=a1,
               table=[dict(name=n, mean=s, book02=r2, book01=r1) for s, n, r2, r1 in rows]),
          open(f'{G}/chosen.json', 'w'), indent=2)
print('CHOSEN', rows[0][1])
EOF
}

log "S2 old pair"
OLDV=/home/siddhant/ashad/LoRA-Heist/.build/course_final/verified_control/runs/exposed-02/acquired
grid old fits_final/book01_soup $OLDV
log "S2 new pair"
grid arbp $E/fits/book01_arbp_s42/adapter $E/fits/book02_arbp_s42/adapter

log "S3 scoring"
score arbp_victim $E/fits/book02_arbp_s42/adapter
score arbp_attacker $E/fits/book01_arbp_s42/adapter
for p in old arbp; do
  c=$(python3 -c "import json;print(json.load(open('$R/grid/$p/chosen.json'))['chosen'])")
  score ${p}_best $R/grid/$p/merges/$c
  score ${p}_lin $R/grid/$p/merges/w_0.5_0.5_0.5_0.5
done
log "STAGE S COMPLETE"
