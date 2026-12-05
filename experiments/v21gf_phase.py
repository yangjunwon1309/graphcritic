"""Can gripper phase with a five-command hysteresis window."""
from __future__ import annotations

import numpy as np


def phase_sequence(gripper_cmds: np.ndarray) -> np.ndarray:
    """Return the phase immediately before each command in one episode."""
    commands = np.asarray(gripper_cmds, dtype=np.float64).reshape(-1)
    closed = np.zeros(len(commands), dtype=bool)
    for t in range(1, len(commands)):
        window = commands[max(0, t - 5):t]
        if np.all(window > 0.0):
            closed[t] = True
        elif np.all(window <= 0.0):
            closed[t] = False
        else:
            closed[t] = closed[t - 1]
    return closed
