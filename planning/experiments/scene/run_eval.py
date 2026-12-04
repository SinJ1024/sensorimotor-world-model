#!/usr/bin/env python3
"""Run a planning eval with the Scene env of the end-effector rule registered.

    python run_eval.py <path to eval.py> --config <eval.yaml> [overrides ...]

The eval code on the cluster (~/smwm-jobs/warmstart/eval.py, the copy every paper eval ran with)
does not know swm/OGBSceneEEF-v0. This launcher imports planning/scene_env.py, which registers the
id with gymnasium, and then runs that eval.py unchanged in the same process (as
experiments/puzzle/run_eval.py does for the puzzle).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # planning/
import scene_env  # noqa: E402,F401  registers swm/OGBSceneEEF-v0

if len(sys.argv) < 2:
    sys.exit(__doc__)
eval_py = str(Path(sys.argv[1]).resolve())
sys.argv = [eval_py] + sys.argv[2:]
runpy.run_path(eval_py, run_name="__main__")
