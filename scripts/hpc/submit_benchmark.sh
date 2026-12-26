#!/bin/bash
# Does the classifier train faster with more cores? Queues five short jobs (4, 8, 16, 32, 64 cores, ~5-10 min each).
# Run on the login node from the project folder:  bash scripts/hpc/submit_benchmark.sh
set -e
for N in 4 8 16 32 64; do
  MEM=$(( N < 16 ? 16 : N * 2 ))
  echo "cores $N: $(qsub -l select=1:ncpus=$N:mem=${MEM}gb scripts/hpc/benchmark.pbs)"
done
