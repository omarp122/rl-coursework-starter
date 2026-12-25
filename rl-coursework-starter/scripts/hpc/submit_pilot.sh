#!/bin/bash
# Queue data preparation, then the smoke test and the pilot (they start only if data preparation succeeds).
# Run on the login node from the project folder:  bash scripts/hpc/submit_pilot.sh      Check progress:  qstat -u $USER
set -e
DATA=$(qsub scripts/hpc/prepare_data.pbs)
SMOKE=$(qsub -W depend=afterok:$DATA scripts/hpc/smoke_test.pbs)
PILOT=$(qsub -W depend=afterok:$DATA scripts/hpc/pilot.pbs)
echo "queued: data $DATA | smoke test $SMOKE | pilot $PILOT"
