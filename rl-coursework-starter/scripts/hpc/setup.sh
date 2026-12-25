#!/bin/bash
# One-time setup on CX3, run on the login node from the project folder:  bash scripts/hpc/setup.sh
# Creates the Python 3.11 environment "ecgrl" and installs requirements.txt (about 10-15 minutes). Safe to rerun.
set -e
module load miniforge/3
[ -d ~/miniforge3 ] || miniforge-setup
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda env list | grep -q '^ecgrl ' || conda create -y -n ecgrl python=3.11
conda activate ecgrl
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
python -c "import tensorflow, torch, wfdb; print('OK: tensorflow', tensorflow.__version__, '| torch', torch.__version__)"
