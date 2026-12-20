"""Simulation-only, causal history identification; the adaptive controller is not RL."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import numpy as np
from pathlib import Path
import csv, json, statistics, argparse, itertools
from robot_arm_rl.dynamics import PhysicalParams, model_terms, rk4_step
from robot_arm_rl.reference import PeriodicReference
from robot_arm_rl.controllers import ComputedTorque
from robot_arm_rl.env import ANGLE_LIMIT_RAD, SPEED_LIMIT_RAD_S
NOM=np.array([1.,1.,.05,.05])
SCALE=np.array([.25,.25,.05,.05])
LO=np.array([.65,.65,.0,.0]); HI=np.array([1.4,1.4,.15,.15])
H=.02; SUB=.002; N=200
LIMIT=np.array([20.,8.])
def params(theta): return PhysicalParams(.5,.5,*theta,9.81,0.)
def coeff(q,v):
    """Outputs columnwise momentum M*v and C+G+Bv-dot(M)*v coefficients."""
    x,y=q; a,b=v
    s,c=np.sin(y),np.cos(y)
    c1,c12=np.cos(x),np.cos(x+y)
    k=.125; j=(.5*.5)/3
    mom=np.array([[j*a, (.25+j+2*k*c)*a +(j+k*c)*b,0.,0.],
                  [0.,(j+k*c)*a+j*b,0.,0.]])
    vec=np.array([[9.81*.25*c1,9.81*(.5*c1+.25*c12),a,0.],
                  [0.,k*s*a*(a+b)+9.81*.25*c12,0.,b]])
    return mom,vec
class History:
    def __init__(self,z,window=5):
        self.window=window; self.states=[z.copy()]; self.torques=[]
        self.latest=NOM.copy(); self.gram=np.zeros((4,4)); self.rhs=np.zeros(4)
    def push(self,u,z):
        self.torques.append(u.copy());self.states.append(z.copy())
        if len(self.torques)%self.window:return self.latest
        ms=np.array([coeff(z[:2],z[2:]) for z in self.states[-self.window-1:]])
        Y=ms[-1,0]-ms[0,0]+ H*(ms[1:-1,1].sum(axis=0)+(ms[0,1]+ms[-1,1])*.5)
        U=H*np.array(self.torques[-self.window:]).sum(axis=0)
        A=Y*SCALE
        self.gram+=A.T@A
        self.rhs+=A.T@(U-Y@NOM)
        # Discrete data-integral units: prior expressed in physical dispersion, not true parameters.
        ldiag=np.array([.0002,.0002,.00006,.00006])
        self.latest=np.clip(NOM+SCALE*np.linalg.solve(self.gram+np.diag(ldiag),self.rhs),LO,HI)
        return self.latest

def sample_grid():
    # Versioned, fixed before running; distinct from published A–F rows.
    rng=np.random.default_rng(140901)
    groups={
        'Bmass':[(1,.83,.05,.05),(1,.89,.05,.05),(1,1.10,.05,.05),(1,1.17,.05,.05)],
        'Cfriction':[(1.,1.,.060,.039),(1.,1.,.041,.062),(1.,1.,.058,.064),(1.,1.,.036,.043)],
        'Dcombined':[(.90,1.10,.057,.042),(1.15,.88,.042,.058),(.87,.86,.061,.044),(1.09,1.16,.037,.060)],
    }
    for idx,(g,truth) in enumerate((g,p) for g,sets in groups.items() for p in sets):
        for st in range(3):
            offset=rng.uniform(-2,2,2)
            yield idx,st,g,np.array(truth),offset

def simulate(truth,offset,path,noise,nonce,adaptive):
    ct=ComputedTorque(params(NOM),64.,16.,LIMIT)
    physical=params(truth)
    ref=PeriodicReference([-55,70],[-18,38] if path=='transfer' else [-15,40],4)
    desired=np.array([ref.at(k*H) for k in range(N+1)])
    z=np.r_[desired[0,0]+np.deg2rad(offset),[0.,0.]]
    gen=np.random.default_rng(nonce)
    sig={'clean':np.array([0.,0.,0.,0.]),'mild':np.array([.0005,.0005,.005,.005]),'stress':np.array([.002,.002,.025,.025])}[noise]
    samples=gen.normal(size=(N+1,4))*sig
    history=History(z+samples[0])
    sq=[]; j=0.; near=0; picks={}
    margin=0.; max_angle=0.
    for k in range(N):
        obs=z+samples[k]
        if adaptive:ct.nominal=params(history.latest)
        _,u=ct.command(obs,desired[k])
        j+=H*(u@u); near+=np.max(np.abs(u)/LIMIT)>=.99
        for _ in range(10):
            z=rk4_step(z,u,physical,SUB)
            if not np.all(np.isfinite(z)):raise RuntimeError('invalid integration')
            margin=max(margin,np.max(np.abs(z[2:])))
            max_angle=max(max_angle,np.max(np.abs(z[:2])))
            if max_angle>ANGLE_LIMIT_RAD or margin>SPEED_LIMIT_RAD_S:
                raise RuntimeError(f'physical limit reached: {max_angle=}, {margin=}')
        sq.append(np.rad2deg(z[:2]-desired[k+1,0])**2)
        history.push(u,z+samples[k+1])
        if k+1 in (5,10,25,50,100,200):
            picks[k+1]=[history.latest.copy(),np.linalg.eigvalsh(history.gram)]
    joint=np.sqrt(np.mean(sq,axis=0))
    return dict(rmse=float(np.mean(joint)),rmse1=float(joint[0]),rmse2=float(joint[1]),effort=j,near_pct=100*near/N,max_speed=margin,max_angle=max_angle,est5=picks[5][0].tolist(),est25=picks[25][0].tolist(),est50=picks[50][0].tolist(),est200=picks[200][0].tolist(),ev25=picks[25][1].tolist(),ev200=picks[200][1].tolist())
def run(dest,noise,paths):
    records=[]
    for idx,start,group,truth,offset in sample_grid():
        for path in paths:
            nseed=140701+idx*50+start+1000*(path=='transfer')
            a=simulate(truth,offset,path,noise,nseed,False)
            b=simulate(truth,offset,path,noise,nseed,True)
            records.append(dict(noise=noise,case=idx,start=start,path=path,group=group,truth=truth.tolist(), offset=offset.tolist(),nominal=a,adaptive=b))
    dest.write_text(json.dumps(records,indent=2))
    summarize(records)
def summarize(z):
    unit='kg,kg,N m s/rad,N m s/rad'
    for group in ['all','Bmass','Cfriction','Dcombined']:
        a=[r for r in z if group=='all' or group==r['group']]
        c=np.mean([r['nominal']['rmse'] for r in a]); d=np.mean([r['adaptive']['rmse'] for r in a])
        x=[r['adaptive']['rmse']<r['nominal']['rmse'] for r in a]
        err=np.array([np.array(r['adaptive']['est200'])-r['truth'] for r in a])
        e25=np.array([np.array(r['adaptive']['est25'])-r['truth'] for r in a])
        e0=np.array([NOM-r['truth'] for r in a])
        cond=np.median([r['adaptive']['ev200'][-1]/r['adaptive']['ev200'][0] for r in a])
        print(group, 'n',len(a), 'classic/adaptive',round(c,4),round(d,4),'reduction%',round(100*(c-d)/c,2),'wins',sum(x),'prior MAE',np.mean(abs(e0),axis=0).round(5),'t=.5 MAE',np.mean(abs(e25),axis=0).round(5),'4s MAE',np.mean(abs(err),axis=0).round(5),'gram cond',round(cond,1))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--noise',choices=['clean','mild','stress'],default='clean')
    a.add_argument('--paths',nargs='+',choices=['primary','transfer'],default=['primary'])
    args=a.parse_args()
    run(Path('out-'+args.noise+'.json'),args.noise,args.paths)
