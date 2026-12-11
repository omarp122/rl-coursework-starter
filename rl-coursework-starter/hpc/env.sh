# Sourced by every job script: loads conda and the project's environment on an Imperial CX3 compute node.
module load miniforge/3
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda activate ecgrl
# Use exactly the CPU cores the job was given. nproc counts the cores PBS bound the job to; on CX3, NCPUS
# can read 1 even when the job asked for more (seen in the pilot's metadata.json), so it is not used.
CORES=$(nproc)
export OMP_NUM_THREADS=$CORES
export TF_NUM_INTRAOP_THREADS=$CORES
export TF_NUM_INTEROP_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2
echo "host $(hostname), cores $CORES, python $(python --version 2>&1), started $(date)"
