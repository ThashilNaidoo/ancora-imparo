########################################################################################################################
#                                                     Environment                                                      #
# ==================================================================================================================== #
#                                  Source this before running anything: source env.sh                                  #
#                     The project's .venv sits on top of PhysTwin's packages, which are only read                      #
########################################################################################################################
export ANCORA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PHYSTWIN_ROOT="${PHYSTWIN_ROOT:-$HOME/PhysTwin}"
export CUDA_HOME=/usr/local/cuda
export PATH="$ANCORA_ROOT/.venv/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CC=gcc-14 CXX=g++-14 NVCC_CCBIN=g++-14
export PYTHONPATH="$ANCORA_ROOT:$PHYSTWIN_ROOT:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1   # no __pycache__ files inside ~/PhysTwin
export WANDB_MODE=disabled         # PhysTwin's trainer calls wandb; nothing is uploaded
export DISPLAY="${DISPLAY:-:0}"
