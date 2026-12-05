"""Transport observation adapter shared by the probe and simulator workers."""
import json

import numpy as np

from v21oc_oracle_continuous_adv import _LightRobomimicWrapper


class TransportEnv(_LightRobomimicWrapper):
    obs_keys = ("robot0_eef_pos", "robot0_eef_quat_site", "robot0_gripper_qpos",
                "robot1_eef_pos", "robot1_eef_quat_site", "robot1_gripper_qpos", "object-state")

    def __init__(self, raw):
        super().__init__(raw)
        self.max_episode_length = 800


def make_env(path):
    import h5py
    import robosuite

    with h5py.File(path, "r") as dataset:
        metadata = json.loads(dataset["data"].attrs["env_args"])
    kwargs = dict(metadata["env_kwargs"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    return TransportEnv(robosuite.make(metadata["env_name"], **kwargs))
