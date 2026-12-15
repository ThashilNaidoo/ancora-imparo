#!/usr/bin/env bash
########################################################################################################################
#                                                   Retrain One Case                                                   #
# ==================================================================================================================== #
#            PhysTwin's stage 2 (per-spring stiffness, Adam) from the authors' stage-1 (CMA-ES) parameters,            #
#                     then inference and the authors' metrics. Default case: double_stretch_sloth                      #
#                      The trainer cannot resume mid-run, so each stage is the unit of resumption                      #
#                               An unfinished train folder is moved aside, never deleted                               #
########################################################################################################################
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
c=${1:-double_stretch_sloth}
W=$("$ANCORA_ROOT/scripts/make_workspace.sh" retrain "$c")
cd "$W"
tf=$(python -c "import json;print(json.load(open('data/different_types/$c/split.json'))['train'][1])")
if [ ! -f "experiments/$c/.trained" ]; then
  [ -d "experiments/$c/train" ] && mv "experiments/$c/train" "experiments/$c/train_unfinished_$(date +%s)"
  s=$(date +%s)
  python "$ANCORA_ROOT/scripts/train_launcher.py" --base_path ./data/different_types --case_name "$c" \
      --train_frame "$tf" > "logs/train_$c.log" 2>&1 && touch "experiments/$c/.trained" || { echo TRAIN_FAILED; exit 1; }
  echo "train_seconds $(( $(date +%s) - s ))" | tee "logs/train_time_$c.txt"
fi
if [ ! -f "experiments/$c/.inferred" ]; then
  python "$PHYSTWIN_ROOT/inference_warp.py" --base_path ./data/different_types --case_name "$c" \
      > "logs/infer_$c.log" 2>&1 && touch "experiments/$c/.inferred" || { echo INFER_FAILED; exit 1; }
fi
python "$PHYSTWIN_ROOT/evaluate_chamfer.py" > logs/eval_chamfer.log 2>&1
python "$PHYSTWIN_ROOT/evaluate_track.py" > logs/eval_track.log 2>&1
echo RETRAIN_FINISHED
