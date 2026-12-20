import numpy as np
from pilot import CFG, RewardEnv, shaped, freeze, ROOT
from robot_arm_rl.scenarios import read_scenarios
from robot_arm_rl.train import StudyTrainingEnv
x=freeze()
t,s=[read_scenarios(ROOT/f"{k}.csv") for k in ("tune","screen")]
assert len(t)==12 and len(s)==24
assert set((v.values,v.offsets_deg) for v in t).isdisjoint((v.values,v.offsets_deg) for v in s)
a=StudyTrainingEnv(CFG,"randomized",11)
b=RewardEnv(CFG,11,"control")
np.testing.assert_equal(a.reset(seed=11)[0],b.reset(seed=11)[0])
for out1,out2 in zip(a.step([0.3,0.2])[:4],b.step([0.3,0.2])[:4]):np.testing.assert_equal(out1,out2)
_,r,term,trunc,info=b.step([.2,.3])
for v in ("precision","progress"):
    q=shaped(v,r,info,term)
    assert np.isfinite(q)
    if v=="precision":assert q>0 and shaped(v,r,info,True)<-9
print("OK: held data is disjoint; matched physics, caps and original-reward transition; bounded alternate reward.")
