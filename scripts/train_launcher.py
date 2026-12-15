"""Run PhysTwin's own train_warp.py with only its side effects replaced.

 - wandb: replaced by a stub that appends the logged numbers to loss_log.jsonl (nothing uploaded)
 - visualize_pc: skipped, because OpenCV here has no H.264 encoder and the missing video
   file makes the trainer crash
The simulator, losses and optimiser are PhysTwin's, untouched.
Usage (from a workspace): python train_launcher.py <train_warp.py arguments>
"""
import json
import os
import runpy
import sys
import types

import qqtt.engine.trainer_warp as trainer_warp


########################################################################################################################
#                                                Replaced Side Effects                                                 #
# ==================================================================================================================== #
#                wandb logging goes to loss_log.jsonl. visualize_pc is skipped (no H.264 encoder here)                 #
#                            The simulator, losses and optimiser are PhysTwin's, untouched                             #
########################################################################################################################
LOG = open("loss_log.jsonl", "a", buffering=1)


def log(values, step=None, **_):
    LOG.write(json.dumps({"step": step, **{k: float(v) for k, v in values.items() if k != "video"}}) + "\n")


trainer_warp.wandb = types.SimpleNamespace(
    init=lambda **_: None, log=log, finish=lambda: None, Video=lambda *a, **k: None)
trainer_warp.visualize_pc = lambda *a, **k: None


########################################################################################################################
#                                                Run PhysTwin's Trainer                                                #
# ==================================================================================================================== #
#                      Runs train_warp.py as if it were started directly, with the same arguments                      #
########################################################################################################################
script = os.path.join(os.environ["PHYSTWIN_ROOT"], "train_warp.py")
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
