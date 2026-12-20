from copy import deepcopy
import math

import pytest

from robot_arm_rl.final_verify import verify_episode


@pytest.fixture
def failed_step():
    episode = dict(study_id="fixture", method="ct", seed_id="none", path_id="dummy", case_id="mock",
                   start_id=1, n=1, q1_start_rad=0, q2_start_rad=0, dq1_start_rad_s=0, dq2_start_rad_s=0,
                   complete=False, reason="speed_limit", duration_s=0.002)
    episode.update(dict.fromkeys(("rmse1_deg", "rmse2_deg", "peak1_deg", "peak2_deg", "joint_score_deg",
                                  "effort_nm2_s", "near_limit_pct")))
    rew=math.exp(-0.1*(8.0+1e-8)**2/(2*2**2))-0.02/2-10.0
    episode["return"]=rew
    step={**{k:episode[k] for k in ("study_id","method","seed_id","path_id","case_id","start_id")},
          "decision_idx":1,"t0_s":0.0,"t1_s":0.002,"substeps":1,
          "state0_rad_rad_s":[0,0,0,0],"state1_rad_rad_s":[0,0,8.0+1e-8,0],
          "ref0_rad_rad_s_rad_s2":[0]*6,"ref1_rad_rad_s_rad_s2":[0]*6,
          "action_raw":[2,0],"action_applied":[1,0],"torque_nm":[20,0],
          "q_error_rad":[0,0],"dq_error_rad_s":[-8.0-1e-8,0],"reward_terms":{"E":0,"V":(8.0+1e-8)**2/8,"U":0.5},
          "reward":rew,"terminated":True,"truncated":False,"reason":"speed_limit"}
    return episode, step, {"physics_step_s":0.002,"limits_nm":[20,8]}


def test_valid_early_physical_failure(failed_step):
    episode,step,plan=failed_step
    assert verify_episode(episode,[step],plan)=={}


@pytest.mark.parametrize("column,value", [
    ("t1_s", 0.02), ("torque_nm", [21.0,0.0]), ("terminated", False),
    ("decision_idx", 2), ("q_error_rad", [0.1,0.0]), ("reason","time_limit")])
def test_corrupt_transition_rejected(failed_step,column,value):
    episode,step,plan=deepcopy(failed_step)
    step[column]=value
    with pytest.raises(ValueError):
        verify_episode(episode,[step],plan)
