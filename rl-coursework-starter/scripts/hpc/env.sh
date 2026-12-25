# Sourced by every job script: loads conda and the project's environment on an Imperial CX3 compute node.
module load miniforge/3
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ecgrl
# Use exactly the CPU cores the job was given: the cores PBS bound the job to (CPU affinity). On CX3, NCPUS and
# OMP_NUM_THREADS are preset to 1 whatever the job asked for (seen in metadata.json), and `nproc` follows
# OMP_NUM_THREADS, so neither is used.
CORES=$(python -c "import os; print(len(os.sched_getaffinity(0)))")
export OMP_NUM_THREADS=$CORES
export TF_NUM_INTRAOP_THREADS=$CORES
export TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
echo "host $(hostname), cores $CORES, python $(python --version 2>&1), started $(date)"
