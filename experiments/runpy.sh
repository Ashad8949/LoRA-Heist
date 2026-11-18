#!/bin/bash
set -u
cd /home/siddhant/ashad/LoRA-Heist
source .build/specialist_curriculum/env.sh
exec "$py" "$@"
