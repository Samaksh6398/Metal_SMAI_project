"""model_training/_common.py for this PC (the cloud workspace kept one beside MetaL/; the training, validation and test
scripts import it): the thread count (NTHREADS, default 2) and the robot config loader."""
import os

import torch

torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))

from MetaL.config import RobotConfig  # noqa: E402


def load_cfg(path):
    return RobotConfig.from_json(path) if path else RobotConfig()
