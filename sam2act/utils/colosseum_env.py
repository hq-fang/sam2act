"""
Evaluation environment for The Colosseum (https://robot-colosseum.github.io).

The tasks, their scene files and the perturbations come from the `colosseum`
package (https://github.com/robot-colosseum/robot-colosseum), which has to be
installed next to the RLBench and PyRep versions of this repository.
"""
import json
import multiprocessing
import os
import pickle
import traceback

import numpy as np
from omegaconf import OmegaConf

from colosseum import (
    ASSETS_CONFIGS_FOLDER,
    ASSETS_JSON_FOLDER,
    TASKS_PY_FOLDER,
    TASKS_TTM_FOLDER,
)
from colosseum.rlbench.extensions.environment import EnvironmentExt
from colosseum.rlbench.utils import name_to_class
from rlbench.backend.const import EPISODES_FOLDER, LOW_DIM_PICKLE, VARIATIONS_FOLDER

from sam2act.utils.custom_rlbench_env import CustomMultiTaskRLBenchEnv2


def _add(expression):
    return sum(int(term) for term in str(expression).split("+"))


# Four of the benchmark's task configs compute a seed with "${eval: '42 + 1'}". The
# benchmark's own tools register Python's eval for it; an addition is all it takes.
if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", _add)

NO_PERTURBATION = "no_variations"

# Name of each perturbation in the benchmark, and the index that its test data
# folders carry (<task>_<index>). These are the ones of the paper: 12 single
# perturbations and all of them together. The benchmark has four more, which are
# left out here: 13 and 15 (RLBench variations), 16 (friction) and 17 (mass).
PERTURBATIONS = {
    NO_PERTURBATION: 0,
    "all_mixed": 1,
    "manip_obj_color": 2,
    "recv_obj_color": 3,
    "manip_obj_tex": 4,
    "recv_obj_tex": 5,
    "manip_obj_size": 6,
    "recv_obj_size": 7,
    "light_color": 8,
    "table_color": 9,
    "table_texture": 10,
    "distractor": 11,
    "background_texture": 12,
    "camera_pose": 14,
}


def get_colosseum_tasks():
    return sorted(
        f[: -len(".json")] for f in os.listdir(ASSETS_JSON_FOLDER) if f.endswith(".json")
    )


def _get_strategy(task, perturbation):
    with open(os.path.join(ASSETS_JSON_FOLDER, f"{task}.json"), "r") as fp:
        strategy = json.load(fp)["strategy"][PERTURBATIONS[perturbation]]
    assert strategy["variation_name"] == perturbation, strategy["variation_name"]
    return strategy


def get_perturbations(task):
    """names of the perturbations that the benchmark defines for this task"""
    return [name for name in PERTURBATIONS if _get_strategy(task, name)["enabled"]]


def get_env_config(task, perturbation, seed=None):
    """the benchmark's scene config for a task, with only this perturbation on"""
    cfg = OmegaConf.load(os.path.join(ASSETS_CONFIGS_FOLDER, f"{task}.yaml"))
    if seed is not None:
        cfg.env.seed = seed
    for variation in _get_strategy(task, perturbation)["variations"]:
        for factor in cfg.env.scene.factors:
            if factor.variation == variation["type"] and variation["name"] in (
                "any",
                factor.get("name"),
            ):
                factor.enabled = variation["enabled"]
    if perturbation != NO_PERTURBATION and not any(
        factor.get("enabled", True) for factor in cfg.env.scene.factors
    ):
        print(
            f"WARNING: the benchmark's configs of {task} change nothing in the scene "
            f"for {perturbation}; this is an evaluation without perturbation"
        )
    return cfg.env


class ColosseumRLBenchEnv(CustomMultiTaskRLBenchEnv2):
    """
    One task under one perturbation.

    :param same_sample: every episode shows the same sample of the perturbation,
        the first one that its seed gives. This is what the benchmark's RVT
        baseline does by starting the simulator again for every episode. If
        False, every episode draws a new sample.
    """

    def __init__(
        self,
        task,
        perturbation,
        observation_config,
        action_mode,
        dataset_root,
        headless=True,
        perturbation_seed=None,
        same_sample=True,
        **kwargs,
    ):
        super().__init__(
            task_classes=[name_to_class(task, TASKS_PY_FOLDER)],
            observation_config=observation_config,
            action_mode=action_mode,
            dataset_root=dataset_root,
            headless=headless,
            **kwargs,
        )
        self._rlbench_env = EnvironmentExt(
            action_mode=action_mode,
            obs_config=observation_config,
            dataset_root=dataset_root,
            headless=headless,
            path_task_ttms=TASKS_TTM_FOLDER,
            env_config=get_env_config(task, perturbation, perturbation_seed),
        )
        self._same_sample = same_sample
        self._episodes_path = self._find_episodes(
            dataset_root, task, f"{task}_{PERTURBATIONS[perturbation]}"
        )

    @staticmethod
    def _find_episodes(dataset_root, task, name):
        # the archives of the test set unpack to <task>/<task>_<index>/...
        candidates = [
            os.path.join(dataset_root, *folder, VARIATIONS_FOLDER % 0, EPISODES_FOLDER)
            for folder in ((task, name), (name,))
        ]
        for path in candidates:
            if os.path.isdir(path):
                return path
        raise FileNotFoundError(f"No test episodes of {name}, looked for: {candidates}")

    def reset_to_demo(self, i, variation_number=-1):
        # Only the random state of the stored episode is needed to restore the
        # initial scene. The images are not read: the test set has no overhead
        # camera, which RLBench's own loader insists on.
        with open(
            os.path.join(self._episodes_path, f"episode{i}", LOW_DIM_PICKLE), "rb"
        ) as fp:
            demo = pickle.load(fp)

        if self._same_sample:
            # (empty before the first episode, which creates them)
            for variation in self._rlbench_env._scene._var_manager._variations:
                variation._rng = np.random.default_rng(variation._seed)

        self._i = 0
        self._task.set_variation(0)
        descriptions, obs = self._task.reset_to_demo(demo)
        self._lang_goal = descriptions[0]

        self._previous_obs_dict = self.extract_obs(obs)
        self._record_current_episode = False
        self._episode_index += 1
        self._recorded_images.clear()
        return self._previous_obs_dict


def _run_env(conn, kwargs):
    try:
        env = ColosseumRLBenchEnv(**kwargs)
        env.eval = True
        conn.send((True, None))
        while True:
            name, args = conn.recv()
            result = getattr(env, name)(*args)
            conn.send((True, (result, env._lang_goal)))
            if name == "shutdown":
                break
    except Exception:
        conn.send((False, traceback.format_exc()))


class ColosseumEnvProcess:
    """
    ColosseumRLBenchEnv in a process of its own, with the methods that a rollout
    needs. CoppeliaSim is not safe to launch a second time in the same process,
    and every combination of task and perturbation needs a new launch.
    """

    active_task_id = 0

    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._start()

    def _start(self):
        context = multiprocessing.get_context("spawn")
        self._conn, child_conn = context.Pipe()
        self._process = context.Process(
            target=_run_env, args=(child_conn, self._kwargs), daemon=True
        )
        self._process.start()
        child_conn.close()
        self._lang_goal = "unknown goal"
        self._receive()

    def _receive(self, message=None):
        try:
            if message is not None:
                self._conn.send(message)
            ok, result = self._conn.recv()
        except (EOFError, ConnectionError):
            self._process.join()
            raise RuntimeError(
                f"The simulator process ended with exit code {self._process.exitcode}"
            ) from None
        if not ok:
            raise RuntimeError(f"Error in the simulator process:\n{result}")
        return result

    def _call(self, name, *args):
        result, self._lang_goal = self._receive((name, args))
        return result

    def launch(self):
        return self._call("launch")

    def reset_to_demo(self, i):
        try:
            return self._call("reset_to_demo", i)
        except RuntimeError as error:
            # With another object size, RLBench sometimes finds no place for the task
            # after earlier episodes in the same simulator, but does in a new one. A new
            # simulator starts the samples of the perturbation again, so this is only
            # done if all episodes have the same sample.
            if "TaskEnvironmentError" not in str(error) or not self._kwargs.get(
                "same_sample", True
            ):
                raise
        print(f"Episode {i} could not be placed, trying again in a new simulator")
        self.shutdown()
        self._start()
        self.launch()
        return self._call("reset_to_demo", i)

    def step(self, act_result):
        return self._call("step", act_result)

    def shutdown(self):
        """Ends the simulator process. Also works after an error, and twice."""
        if self._process.is_alive():
            try:
                self._conn.send(("shutdown", ()))
                self._process.join(timeout=60)
            except ConnectionError:
                pass  # the process has ended in the meantime
            if self._process.is_alive():
                self._process.kill()
        self._process.join()
        self._conn.close()
