#!/usr/bin/env bash
########################################################################################################################
#                                                      Workspace                                                       #
# ==================================================================================================================== #
#         A folder that looks like ~/PhysTwin to its scripts (they use relative paths) but keeps outputs here          #
#          Inputs are symlinks, outputs are real folders. Usage: scripts/make_workspace.sh <name> [case ...]           #
########################################################################################################################
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
name=$1; shift
W="$ANCORA_ROOT/workspace/$name"
mkdir -p "$W/data/different_types" "$W/experiments" "$W/results" "$W/logs"
for d in configs assets gaussian_output experiments_optimization; do
  ln -sfn "$PHYSTWIN_ROOT/$d" "$W/$d"
done
for c in "$@"; do
  ln -sfn "$PHYSTWIN_ROOT/data/different_types/$c" "$W/data/different_types/$c"
  mkdir -p "$W/experiments/$c"
done
echo "$W"
