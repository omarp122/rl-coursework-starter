#!/bin/bash
# Submit every main job in the right order. Run on the login node from the project folder:  bash hpc/submit_main.sh
# (This only queues jobs; the work runs on compute nodes.) Afterwards:  qstat -u $USER
set -e
NOISE=$(qsub hpc/prepare_noise.pbs)
ADAPT=$(qsub hpc/adaptive.pbs)
CONST=$(qsub hpc/constant.pbs)
AGENT=$(qsub -W depend=afterok:${ADAPT}:${NOISE} hpc/agent.pbs)
echo "noise $NOISE | adaptive $ADAPT | constant $CONST | agent $AGENT (starts when adaptive and noise succeed)"
