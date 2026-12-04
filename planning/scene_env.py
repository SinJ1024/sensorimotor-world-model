"""OGBench Scene with LeWAM's end-effector success condition: ``swm/OGBSceneEEF-v0``.

stable-worldmodel 0.0.6 registers ``swm/OGBScene-v0`` on its own copy of OGBench's ``SceneEnv``.
In task mode its success rule looks at the objects only (``SceneEnv.post_step``): the cube within
4 cm of its target, both buttons in their target state, drawer and window within 4 cm. With the goal
25 steps after the start, 44 of the 100 eval tasks already meet that rule at their start, because the
expert seldom moves more than one object in 25 steps. LeWAM (Fu et al., 2026) adds a second
condition, and this module adds it the same way puzzle_env.py does for Puzzle:

``set_goal_effector(goal_effector)``
    Goal callable: stores the end-effector position of the goal frame (dataset column
    ``proprio_effector_pos``). Success then also needs the pinch site within ``eef_threshold``
    (env kwarg, metres) of that position.

With the default ``eef_threshold=inf``, or when the eval config does not call ``set_goal_effector``,
the success rule is the vendored env's, unchanged. Dynamics, rendering and the other goal callables
(``set_state``, ``set_cube_target_pos``, ``set_target_button_state``, ``set_target_drawer_pos``,
``set_target_window_pos``) are those of ``swm/OGBScene-v0``: the class here is a subclass of the
class that id is registered with.

Adapted from LeWAM's ``lewam/envs/scene_env.py`` (MIT licence, github.com/MinghaoFu/lewam at
83c4703), which patches stable-worldmodel's file instead of subclassing it. Import this module
before ``gym.make``: ``eval.py`` does it when the env id is asked for, and
``experiments/scene/run_eval.py`` does it for an eval.py that does not.
"""
import importlib
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import stable_worldmodel  # noqa: F401  registers swm/OGBScene-v0

BASE_ID = "swm/OGBScene-v0"
ENV_ID = "swm/OGBSceneEEF-v0"


def _base_class():
    """The class that stable-worldmodel registers swm/OGBScene-v0 with."""
    spec = gym.spec(BASE_ID)
    entry = spec.entry_point
    if isinstance(entry, str):
        module, _, name = entry.partition(":")
        entry = getattr(importlib.import_module(module), name)
    if not isinstance(entry, type):
        raise TypeError(f"{BASE_ID} is registered with {entry!r}, not with a class: cannot subclass it")
    return entry, dict(spec.kwargs or {})


SceneEnv, BASE_KWARGS = _base_class()


class GoalEffectorSceneEnv(SceneEnv):
    """stable-worldmodel's SceneEnv whose task success can also require the goal frame's end effector."""

    def __init__(self, *args, eef_threshold=float("inf"), **kwargs):
        self._eef_threshold = float(eef_threshold)
        self._goal_eef = None
        self._eef_dist = float("nan")
        self._object_success = False
        super().__init__(*args, **kwargs)

    def set_goal_effector(self, goal_effector=None):
        """Goal callable. None (the column was not loaded) keeps the objects-only rule."""
        self._goal_eef = (
            None if goal_effector is None else np.asarray(goal_effector, dtype=np.float64).reshape(-1)[:3].copy()
        )

    def post_step(self):
        super().post_step()  # task mode: self._success = cube, buttons, drawer and window as in the goal
        self._object_success = bool(self._success)
        if self._goal_eef is not None and self._mode == "task":
            cur = np.asarray(self._data.site_xpos[self._pinch_site_id][:3], dtype=np.float64)
            self._eef_dist = float(np.linalg.norm(cur - self._goal_eef))
            if self._success and np.isfinite(self._eef_threshold) and self._eef_dist >= self._eef_threshold:
                self._success = False

    def reset(self, *args, **kwargs):
        self._goal_eef = None
        self._eef_dist = float("nan")
        self._object_success = False
        out = super().reset(*args, **kwargs)
        # OGBench compiles the MuJoCo model at the first reset, which also sets the pinch site id
        # (ManipSpaceEnv.post_compilation): only from here on can the rule read the end effector.
        for name in ("_pinch_site_id", "_data", "_mode"):
            if getattr(self, name, None) is None:
                raise AttributeError(f"{type(self).__name__}: the Scene env has no {name}; the end-effector rule needs it")
        return out


def make_scene_env(**kwargs):
    return GoalEffectorSceneEnv(**{**BASE_KWARGS, **kwargs})


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=make_scene_env, max_episode_steps=gym.spec(BASE_ID).max_episode_steps)
