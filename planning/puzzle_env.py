"""OGBench Puzzle (3x3 "Lights Out" buttons, UR5e arm) as a planning-eval env: ``swm/OGBPuzzle-v0``.

stable-worldmodel 0.0.6 vendors OGBench's cube, scene and maze envs but not the puzzle. This module
registers the id on a thin subclass of OGBench's own ``PuzzleEnv`` (dynamics and rendering are
OGBench's, unchanged: the data, Hugging Face ``LeWAM/lewam-puzzle``, was collected with it) and adds
what an eval that starts from a dataset row needs:

``set_state(qpos, qvel, button_states)``
    OGBench's own call, with the button states cast to int (the h5 column may be float).
``set_target_button_states(target_button_states)``
    Makes the goal frame's whole button configuration the target. In task mode the env's success
    is "every button equals its target" (``PuzzleEnv.post_step``); OGBench itself only offers
    ``set_new_target``, which flips one random button for data collection.
``set_goal_effector(goal_effector)``
    Optional second condition, LeWAM's protocol: the end effector must also be within
    ``eef_threshold`` (env kwarg, metres) of its position in the goal frame. With the default
    ``eef_threshold=inf``, or when the eval config does not use this callable, success is the
    buttons alone.

Two changes are needed for stable-worldmodel's wrappers and are not in OGBench:
* reset info and step info must hold the same keys (``StackedWrapper`` asserts it), so both are
  ``compute_ob_info()`` plus ``success``; OGBench's reset info also carries a goal observation of
  one of its five fixed tasks, which a dataset eval never uses;
* ``multiview`` (passed by our eval configs to the vendored envs) is accepted and ignored.

Adapted from LeWAM's ``lewam/envs/puzzle_env.py`` (MIT licence, github.com/MinghaoFu/lewam at
83c4703), written as a subclass instead of patches on OGBench's class. Import this module before
``gym.make``: ``eval.py`` does it when the env id is asked for, and
``experiments/puzzle/run_eval.py`` does it for an eval.py that does not.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np

from ogbench.manipspace.envs.puzzle_env import PuzzleEnv

ENV_ID = "swm/OGBPuzzle-v0"


def _as_button_states(values):
    return np.rint(np.asarray(values, dtype=np.float64).reshape(-1)).astype(int)


class GoalPuzzleEnv(PuzzleEnv):
    """OGBench's PuzzleEnv with goal callables for evals that start from dataset rows."""

    def __init__(self, env_type="3x3", *args, eef_threshold=float("inf"), multiview=False, **kwargs):
        if multiview:
            raise ValueError("the puzzle env has one camera: multiview must be false")
        self._eef_threshold = float(eef_threshold)
        self._goal_eef = None
        self._eef_dist = float("nan")
        self._button_success = False
        super().__init__(env_type, *args, **kwargs)

    # ---- state and goal -------------------------------------------------------------------
    def set_state(self, qpos, qvel, button_states):
        states = _as_button_states(button_states)
        if states.shape != (self._num_buttons,):
            raise ValueError(f"button_states has {states.size} entries, the puzzle has {self._num_buttons}")
        super().set_state(
            np.asarray(qpos, dtype=np.float64).reshape(-1),
            np.asarray(qvel, dtype=np.float64).reshape(-1),
            states,
        )
        self._success = False
        self._button_success = False

    def set_target_button_states(self, target_button_states=None):
        """Goal callable. None (the column was not loaded) leaves the target as it is."""
        if target_button_states is None:
            return
        states = _as_button_states(target_button_states)
        if states.shape != (self._num_buttons,):
            raise ValueError(f"target_button_states has {states.size} entries, the puzzle has {self._num_buttons}")
        self._target_button_states = states
        mujoco.mj_kinematics(self._model, self._data)

    def set_goal_effector(self, goal_effector=None):
        """Goal callable. None (the column was not loaded) keeps the success rule buttons-only."""
        self._goal_eef = (
            None if goal_effector is None else np.asarray(goal_effector, dtype=np.float64).reshape(-1)[:3].copy()
        )

    # ---- success --------------------------------------------------------------------------
    def post_step(self):
        super().post_step()  # button logic; task mode: self._success = every button equals its target
        self._button_success = bool(self._success)
        if self._goal_eef is not None:
            cur = np.asarray(self._data.site_xpos[self._pinch_site_id][:3], dtype=np.float64)
            self._eef_dist = float(np.linalg.norm(cur - self._goal_eef))
            if self._success and np.isfinite(self._eef_threshold) and self._eef_dist >= self._eef_threshold:
                self._success = False

    def reset(self, *args, **kwargs):
        self._goal_eef = None
        self._eef_dist = float("nan")
        return super().reset(*args, **kwargs)

    # ---- info: the same keys at reset and at every step -------------------------------------
    def get_reset_info(self):
        info = self.compute_ob_info()
        info["success"] = bool(self._success)
        return info

    def get_step_info(self):
        info = self.compute_ob_info()
        info["success"] = bool(self._success)
        return info


def make_puzzle_env(env_type="3x3", **kwargs):
    return GoalPuzzleEnv(env_type=env_type, **kwargs)


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=make_puzzle_env, max_episode_steps=500)
