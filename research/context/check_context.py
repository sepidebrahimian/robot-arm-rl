import numpy as np
from context_pilot import ContextEnv, CFG, NOM, scenarios
from robot_arm_rl.env import DirectTorqueEnv
a,b=ContextEnv(CFG),DirectTorqueEnv(CFG)
s=scenarios()[0]
opt={"physical_params":s.plant(a.nominal),"start_offset_deg":s.offsets_deg}
x,_=a.reset(options=opt);y,_=b.reset(options=opt)
np.testing.assert_equal(x[:10],y)
np.testing.assert_equal(x[10:],0)
# Equal initial state/observations even for a different hidden plant:
z,_=a.reset(options={"physical_params":a.nominal,"start_offset_deg":s.offsets_deg})
np.testing.assert_equal(z,x)
a.reset(options=opt)
for _ in range(10):
 x,r,term,trunc,info=a.step([.2,.1])
 y,t,tt,ttt,_=b.step([.2,.1])
 np.testing.assert_equal(x[:10],y); assert r==t and (term,trunc)==(tt,ttt)
np.testing.assert_equal(a.history.states[-1],a.state)
assert np.all(np.isfinite(x[10:])) and len(scenarios())==15
print("R15 preserves the 10 original observations and trajectory under identical commands. No hidden plant information in reset observation.")
