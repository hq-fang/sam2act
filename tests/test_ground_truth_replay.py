from multiprocessing import Value
from types import SimpleNamespace

import numpy as np
import pytest

import sam2act  # noqa: F401  (adds the vendored libraries to the path)
from yarr.utils.rollout_generator import RolloutGenerator
from yarr.utils.transition import Transition

EPISODE_LENGTH = 5


def frame(value, ignore_collisions):
    return SimpleNamespace(
        gripper_pose=np.full(7, float(value)),
        gripper_open=1.0,
        ignore_collisions=np.array(ignore_collisions),
    )


@pytest.fixture
def env_module():
    pytest.importorskip("pyrep.backend._sim_cffi", reason="PyRep is not built")
    import sam2act.utils.custom_rlbench_env as module

    return module


def make_env(module, demo=None, index=None):
    env = object.__new__(module.CustomMultiTaskRLBenchEnv2)
    env._demo, env._demo_index = demo, index
    return env


def test_actions_use_the_frame_before_the_keypoint(env_module, monkeypatch):
    demo = [frame(0, 0.0), frame(1, 1.0), frame(2, 0.0)]
    monkeypatch.setattr(env_module, "keypoint_discovery", lambda demo: [2])
    (action,) = make_env(env_module, demo, 3).get_ground_truth_action(3)
    assert action.tolist() == [2.0] * 7 + [1.0, 1.0]


def test_first_frame_as_keypoint_does_not_wrap_around(env_module, monkeypatch):
    demo = [frame(0, 0.0), frame(1, 1.0)]
    monkeypatch.setattr(env_module, "keypoint_discovery", lambda demo: [0])
    (action,) = make_env(env_module, demo, 0).get_ground_truth_action(0)
    assert action[-1] == 0.0


@pytest.mark.parametrize("demo, index", [(None, None), ([frame(0, 0.0)], 1)])
def test_actions_of_another_episode_are_refused(env_module, demo, index):
    with pytest.raises(ValueError, match="reset_to_demo"):
        make_env(env_module, demo, index).get_ground_truth_action(0)


class FakeEnv:
    active_task_id = 0

    def __init__(self, actions):
        self.actions, self.received, self.recorded = actions, [], []
        arm_action_mode = SimpleNamespace(
            record_end=lambda scene, steps, step_scene: self.recorded.append(steps)
        )
        self.env = SimpleNamespace(
            _scene=None, _action_mode=SimpleNamespace(arm_action_mode=arm_action_mode)
        )

    def reset_to_demo(self, i):
        return {"x": np.zeros(1, np.float32)}

    def get_ground_truth_action(self, i):
        return self.actions

    def step(self, act_result):
        self.received.append(act_result.action)
        return Transition({"x": np.zeros(1, np.float32)}, 0.0, False, summaries=[])


def replay(env):
    return list(
        RolloutGenerator("cpu").generator(
            step_signal=Value("i", -1),
            env=env,
            agent=SimpleNamespace(reset=lambda: None),
            episode_length=EPISODE_LENGTH,
            timesteps=1,
            eval=True,
            replay_ground_truth=True,
        )
    )


def test_unsolved_replay_holds_the_last_action_until_the_time_out():
    env = FakeEnv([np.zeros(9), np.ones(9)])
    rollout = replay(env)
    assert [a[0] for a in env.received] == [0, 1, 1, 1, 1]
    assert [t.terminal for t in rollout] == [False] * (EPISODE_LENGTH - 1) + [True]


def test_replay_without_actions_is_an_error():
    with pytest.raises(ValueError, match="No ground-truth actions"):
        replay(FakeEnv([]))
