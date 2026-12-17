"""Observation order shared by HoopCatch policies, including existing PPO weights."""
import numpy as np


def flatten_obs(obs):
    """Accept a single observation or a batch from the vector environment."""
    return np.concatenate((
        obs["hoop"]["pos3d"], obs["hoop"]["axis3d"], obs["hoop"]["v_lin_3d"],
        obs["arm"]["joint_pos"], obs["arm"]["joint_vel"],
        obs["object"]["pos3d"], obs["object"]["v_lin_3d"], obs["object"]["rel_pos3d"],
        obs["prev_action"],
    ), axis=-1)
