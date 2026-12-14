from __future__ import annotations

import numpy as np

from experiments.v21rc import RecoveryController


def _obs(g=0.0, pos=(0.0, 0.0, 0.0)):
    value = np.zeros(23, dtype=np.float64)
    value[:3] = pos
    value[3:7] = (0.0, 0.0, 0.0, 1.0)
    value[7] = g
    return value


def _policy(grip=1.0, *, eligible=1, pos=None):
    def choose(**_kwargs):
        action = np.zeros(35, dtype=np.float32)
        action.reshape(5, 7)[:, 6] = grip
        if pos is not None:
            action.reshape(5, 7)[:, :3] = np.asarray(pos, dtype=np.float32)
        return action, {"eligible": eligible, "phase_closed": False}
    return choose


def _controller(task="canwo", *, q_lo=0.03, q_hi=0.05, open_ok=0.02):
    return RecoveryController(task, {"q_lo": q_lo, "q_hi": q_hi, "open_ok": open_ok}, {}, {})


def test_normal_grasp_returns_to_run():
    c = _controller()
    act, detail = c.decide(0, _obs(0.0), 0, _policy(1.0), {})
    assert detail["close_started"] is True and c.mode == "CLOSE"
    assert np.allclose(act.reshape(5, 7)[:, 6], 1.0)
    c.decide(0, _obs(0.04), 5, _policy(1.0), {})
    act, detail = c.decide(0, _obs(0.04), 10, _policy(1.0), {})
    assert detail["kind"] == "held" and c.mode == "RUN" and c.held
    _, detail = c.decide(0, _obs(0.04), 15, _policy(1.0), {})
    assert detail["rc_state"] == "RUN" and not detail["rc_override"]


def test_empty_hand_opens_backs_and_resumes():
    c = _controller(open_ok=-0.01)
    c.history.append({"frame": -20, "eef_pos": [0.0, 0.0, 0.0],
        "eef_quat": [0.0, 0.0, 0.0, 1.0], "g": 0.0, "eligible": 1})
    c.decide(0, _obs(0.0), 0, _policy(1.0), {})
    _, detail = c.decide(0, _obs(0.0), 5, _policy(1.0), {})
    assert detail["kind"] == "below_band" and detail["rc_state"] == "CLOSE" and c.mode == "OPEN"
    action, detail = c.decide(0, _obs(0.0), 10, _policy(1.0), {})
    assert detail["rc_state"] == "OPEN" and detail["rc_override"]
    assert np.allclose(action.reshape(5, 7)[:, 6], -1.0) and c.mode == "BACK"
    action, detail = c.decide(0, _obs(0.0), 15, _policy(1.0), {})
    assert detail["back_end"] is True and detail["rc_state"] == "BACK"
    assert not detail["rc_override"] and c.mode == "RUN" and c.retries_used == 1


def test_drop_enters_open():
    c = _controller()
    c.held, c.q_s, c.last_gripper, c.last_g = True, 0.04, 1.0, 0.04
    action, detail = c.decide(0, _obs(0.02), 100, _policy(1.0), {})
    assert detail["kind"] == "drop" and detail["rc_state"] == "OPEN"
    assert detail["rc_override"] and c.mode == "OPEN"
    assert np.allclose(action.reshape(5, 7)[:, 6], -1.0)


def test_retry_exhaustion_turns_off():
    c = _controller()
    c.held, c.q_s, c.last_gripper, c.last_g, c.retries_used = True, 0.04, 1.0, 0.04, 2
    _, detail = c.decide(0, _obs(0.02), 100, _policy(1.0), {})
    assert c.mode == "OFF" and detail["rc_state"] == "OFF"
    assert not detail["rc_override"] and c.counts["off_events"] == 1


def test_back_without_candidate_resumes_policy():
    c = _controller()
    c.mode, c.open_start = "OPEN", 0
    action, detail = c.decide(0, _obs(0.03), 5, _policy(-1.0), {})
    assert detail["back"] == "none" and not detail["rc_override"]
    assert c.mode == "RUN" and c.counts["back_none"] == 1
    assert np.allclose(action.reshape(5, 7)[:, 6], -1.0)


def test_canwb_tracker_receives_override_commands():
    phase = {7: {"commands": [0.0], "pending": [1.0]}}
    c = RecoveryController("canwb", {"q_lo": 0.03, "q_hi": 0.05, "open_ok": 0.02}, {}, phase)
    c._seed = 7
    c._override(-1.0)
    assert phase[7]["commands"] == [0.0, 1.0]
    assert phase[7]["pending"] == [-1.0] * 5
