# Sourced by every job script: loads conda and the project's environment on an Imperial CX3 compute node.
module load miniforge/3
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ecgrl
# Use exactly the CPU cores the job asked for (PBS sets NCPUS).
export OMP_NUM_THREADS=${NCPUS:-1}
export TF_NUM_INTRAOP_THREADS=${NCPUS:-1}
export TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
echo "host $(hostname), cores ${NCPUS:-1}, python $(python --version 2>&1), started $(date)"
