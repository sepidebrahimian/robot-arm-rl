"""Deterministic off-by-one, timeout replay bootstrap and terminal-reward unit tests."""
from pathlib import Path
import math,sys,types
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from r28 import GAMMA,CyclicEnv,penalty,compare,model
from robot_arm_rl.env import DirectTorqueEnv
from robot_arm_rl.controllers import load_controller
cfg=Path(sys.argv[1])
for k in range(200):
 raw=-9.5;out=penalty(raw,True,False,k+1,'fixed')
 assert math.isclose((out-(raw+10))*GAMMA**k,-10.,rel_tol=0,abs_tol=1e-12)
 assert penalty(raw,True,False,k+1,'native')==raw
 assert penalty(.5,False,True,k+1,'fixed')==.5
 assert penalty(.5,False,False,k+1,'fixed')==.5
assert penalty(-9.5,True,False,1,'fixed')==-9.5
assert -74.0<penalty(-10.,True,False,200,'fixed')<-73.0
for n,scenario in [(1,'speed_limit'),(42,'angle_limit'),(200,'time_limit')]:
 args={'state':[0,0,9.,0]} if scenario=='speed_limit' else {'state':[3.3,0,0,0],'decision_count':41} if scenario=='angle_limit' else {'decision_count':199}
 a,b=(CyclicEnv(cfg,28101,m) for m in ('native','fixed'))
 for e in (a,b):e.reset(options=args)
 x,y=a.step([0,0]),b.step([0,0])
 np.testing.assert_array_equal(x[0],y[0])
 assert x[2:4]==y[2:4]==(scenario!='time_limit',scenario=='time_limit')
 assert x[4]['end_reason']==y[4]['end_reason']==scenario and x[4]['decision_count']==y[4]['decision_count']==n
 assert y[1]==penalty(x[1],x[2],x[3],n,'fixed')
 # Observe actual SB3 transition masks from equivalent instances.
 for m in ('native','fixed'):
  e=CyclicEnv(cfg,28101,m)
  vec=DummyVecEnv([lambda:e]);vec.set_options(args);vec.reset();o,r,d,i=vec.step(np.zeros((1,2)))
  assert bool(d[0]) and i[0]['TimeLimit.truncated']==(scenario=='time_limit')
print('R28 verified every discounted failure index 0..199; max penalty %.9f; real speed/angle/timeout transitions and identical SB3 timeout flags.'%(10*GAMMA**-199))
