#!/bin/bash
# Queue data preparation, then the smoke test and the pilot (they start only if data preparation succeeds).
# Run on the login node from the project folder:  bash hpc/submit_pilot.sh      Check progress:  qstat -u $USER
set -e
DATA=$(qsub hpc/prepare_data.pbs)
SMOKE=$(qsub -W depend=afterok:$DATA hpc/smoke_test.pbs)
PILOT=$(qsub -W depend=afterok:$DATA hpc/pilot.pbs)
echo "queued: data $DATA | smoke test $SMOKE | pilot $PILOT"
