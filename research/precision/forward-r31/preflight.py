"""Independent zero-residual, cap, reproducible noise and zero-actor checks."""
import sys
from pathlib import Path
import numpy as np, torch
from r31 import Residual,make_model,sdraw,tape
from robot_arm_rl.controllers import load_controller
from robot_arm_rl.env import DirectTorqueEnv
from dataclasses import replace
c=Path(sys.argv[1]); torch.set_num_threads(1)
m=make_model(c,31101);g=np.random.default_rng(311111);n=0
for k in 'BCD':
 for mild in (False,True):
    v,s=sdraw(g,k,0)
    l,r=Residual(c),DirectTorqueEnv(c)
    opt=dict(physical_params=replace(r.nominal,**dict(zip(('m1','m2','b1','b2','mp'),v))),start_offset_deg=s)
    noise_seed=311112
    obs,_=l.reset(options=opt|dict(mild=mild,noise_seed=noise_seed))
    r.reset(options=opt)
    noise=tape(noise_seed,mild);hist=l.ident.History(r.state+noise[0]);ct=load_controller(c,r.nominal)
    for i in range(200):
        action=m.predict(obs,deterministic=True)[0]
        assert np.array_equal(action,[0.,0.])
        obs,_,lt,lu,li=l.step(action)
        ct.nominal=l.ident.params(hist.latest)
        u=ct.command(r.state+noise[i],r.reference.at(r.time_s))[1]
        _,_,rt,ru,ri=r.step(u/r.limits_nm)
        assert (lt,lu)==(rt,ru) and np.array_equal(ri['torque_nm'],li['torque_nm']) and np.array_equal(ri['state_after'],li['state_after'])
        assert np.array_equal(li['residual'],[0.,0.]) and np.array_equal(li['residual_effective'],[0.,0.])
        hist.push(ri['torque_nm'],r.state+noise[i+1]);n+=1
    assert (not lt) and lu
assert n==1200
p=Residual(c)
p.reset(options=dict(state=np.array([-2.8,2.8,0,0])))
_,_,_,_,q=p.step([1,-1])
assert np.array_equal(q['residual'],[.25,-.125]) and np.array_equal(np.abs(q['torque_nm']),[20,8]) and q['extra_clip'].all()
assert np.array_equal(tape(5,True),tape(5,True)) and not np.array_equal(tape(5,True),tape(6,True))
print('Six independent zero comparisons pass; 1,200 exact transitions, initial actor output, saturated output and noise reproduction pass.')
