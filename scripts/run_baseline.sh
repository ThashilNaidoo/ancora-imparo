#!/usr/bin/env bash
########################################################################################################################
#                                                  PhysTwin Baseline                                                   #
# ==================================================================================================================== #
#         Inference with the authors' checkpoints on 4 sloth and 3 zebra cases, then the authors' own metrics          #
#           on (a) our rollouts and (b) the trajectories the authors shipped. A case marked .done is skipped           #
########################################################################################################################
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
CASES=(single_lift_sloth double_lift_sloth double_stretch_sloth single_push_sloth
       single_lift_zebra double_lift_zebra double_stretch_zebra)
W=$("$ANCORA_ROOT/scripts/make_workspace.sh" baseline "${CASES[@]}")
A=$("$ANCORA_ROOT/scripts/make_workspace.sh" authors "${CASES[@]}")
cd "$W"
for c in "${CASES[@]}"; do
  ln -sfn "$PHYSTWIN_ROOT/experiments/$c/train" "$W/experiments/$c/train"   # read-only use
  ln -sfn "$PHYSTWIN_ROOT/experiments/$c/inference.pkl" "$A/experiments/$c/inference.pkl"
  [ -f "$W/experiments/$c/.done" ] && { echo "skip $c"; continue; }
  echo "=== $c $(date +%T)"
  python "$PHYSTWIN_ROOT/inference_warp.py" \
      --base_path ./data/different_types --case_name "$c" > "logs/$c.log" 2>&1 \
    && touch "$W/experiments/$c/.done" || echo "FAILED $c (see $W/logs/$c.log)"
  tail -n 1 "logs/$c.log"
done
for d in "$W" "$A"; do
  cd "$d"
  python "$PHYSTWIN_ROOT/evaluate_chamfer.py" > logs/eval_chamfer.log 2>&1 || echo "chamfer failed in $d"
  python "$PHYSTWIN_ROOT/evaluate_track.py" > logs/eval_track.log 2>&1 || echo "track failed in $d"
done
echo BASELINE_FINISHED
