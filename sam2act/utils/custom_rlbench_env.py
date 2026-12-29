# Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

import numpy as np

from sam2act.libs.peract.helpers.custom_rlbench_env import CustomMultiTaskRLBenchEnv
from sam2act.libs.peract.helpers.demo_loading_utils import keypoint_discovery


class CustomMultiTaskRLBenchEnv2(CustomMultiTaskRLBenchEnv):
    def __init__(self, *args, **kwargs):
        super(CustomMultiTaskRLBenchEnv2, self).__init__(*args, **kwargs)
        self._demo = None
        self._demo_index = None

    def reset(self) -> dict:
        super().reset()
        self._record_current_episode = (
            self.eval
            and self._record_every_n > 0
            and self._episode_index % self._record_every_n == 0
        )
        return self._previous_obs_dict

    def reset_to_demo(self, i, variation_number=-1):
        if self._episodes_this_task == self._swap_task_every:
            self._set_new_task()
            self._episodes_this_task = 0
        self._episodes_this_task += 1

        self._i = 0
        self._task.set_variation(-1)
        d = self._task.get_demos(
            1, live_demos=False, random_selection=False, from_episode_number=i, image_paths=True,
        )[0]

        self._demo = d
        self._demo_index = i
        self._task.set_variation(d.variation_number)
        desc, obs = self._task.reset_to_demo(d)
        self._lang_goal = desc[0]

        self._previous_obs_dict = self.extract_obs(obs)
        self._record_current_episode = (
            self.eval
            and self._record_every_n > 0
            and self._episode_index % self._record_every_n == 0
        )
        self._episode_index += 1
        self._recorded_images.clear()

        return self._previous_obs_dict

    def get_ground_truth_action(self, i):
        """
        :param i: index of the stored episode, the one that reset_to_demo was
            called with last
        :return: the keyframe actions of that episode, as used for training:
            gripper pose, gripper open, ignore collisions
        """
        if self._demo is None or i != self._demo_index:
            raise ValueError(
                f"Call reset_to_demo({i}) first, the current episode is {self._demo_index}"
            )
        actions = []
        for keypoint in keypoint_discovery(self._demo):
            obs_tp1 = self._demo[keypoint]
            obs_tm1 = self._demo[max(0, keypoint - 1)]
            actions.append(
                np.concatenate(
                    [
                        obs_tp1.gripper_pose,
                        [float(obs_tp1.gripper_open), float(obs_tm1.ignore_collisions)],
                    ]
                )
            )
        return actions
