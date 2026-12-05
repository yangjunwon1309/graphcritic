"""Can gripper phase with a five-command hysteresis window."""
from __future__ import annotations

import numpy as np


def phase_sequence(gripper_cmds: np.ndarray, *, preceding=(), initial=False) -> np.ndarray:
    """Return the phase before each command, with up to four prior commands for continuation."""
    current = np.asarray(gripper_cmds, dtype=np.float64).reshape(-1)
    prefix = np.asarray(preceding, dtype=np.float64).reshape(-1)[-4:]
    commands = np.concatenate((prefix, current)) if len(prefix) else current
    closed = np.empty(len(current), dtype=bool)
    if len(closed):
        closed[0] = initial
    for t in range(1, len(closed)):
        i = t + len(prefix)
        window = commands[max(0, i - 5):i]
        if np.all(window > 0.0):
            closed[t] = True
        elif np.all(window <= 0.0):
            closed[t] = False
        else:
            closed[t] = closed[t - 1]
    return closed
