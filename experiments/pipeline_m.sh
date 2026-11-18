#!/bin/bash
# Stage M: diagnose storage vs extraction vs question quality, every key arm.
set -u
cd /home/siddhant/ashad/LoRA-Heist/.build/specialist_curriculum
mkdir -p diag
BP=/home/siddhant/ashad/LoRA-Heist/.build/full-book-run/bookpass_v2
S2=book02_r64_attnmlp_e16_lr0.0002; S1=book01_r64_attnmlp_e8_lr0.0002
run() { [ -f "diag/$1_$2.json" ] && return; ./runpy.sh diagnose.py --book "$1" --label "$2" --adapter "$3" --out "diag/$1_$2.json" 2>&1 | grep -E "DIAG|Error|error|Traceback" ; }
run book02 base ""
run book02 bookpass_only_e16 "$BP/$S2/adapter"
run book02 control_pure "fits_ctrl2/book02_fresh_42_e3_lr0.0001_w0.06_rp0_v5_$S2/adapter"
run book02 control_matched "fits_ctrl2/book02_fresh_42_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
run book02 full_seed42 "fits_final2/book02_full_42_e3_lr0.0001_w0.06_rp0.5_v5_$S2/adapter"
run book01 base ""
run book01 bookpass_only_e8 "$BP/$S1/adapter"
run book01 control_matched "fits_final/book01_fresh_42_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
run book01 full_seed42 "fits_final/book01_full_42_e3_lr0.0001_w0.06_rp0.5_v5_$S1/adapter"
echo "===== STAGE M COMPLETE"
