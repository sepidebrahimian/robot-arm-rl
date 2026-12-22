"""Fixed R83 audit from sealed training-free same-prefix physical traces."""
from collections import defaultdict, Counter
from statistics import mean
import numpy as np
from shadow83 import q, m, FCOL
from bank83 import MODES, NOISE, N

# Prespecified effect and absolute degree tolerances. No magnitude or gain of the carried estimate is fit.
MIN_GAIN=.010  # practical mean absolute elbow forecast improvement at d40
MIN_FRACTION=.10
MIN_SPECIFIC=.006  # load benefit in excess of same-tape no-change
MAX_GUARD=.015  # case/cell mean worsening at both angles
MAX_P95=.080  # local guard on tail of across-case paired MAE deltas, degrees
MAX_D20_LOAD=.015
MATURE=(5,25)
SETTLED=(15,35)
EARLY=(0,5)
PRE=(-20,-2)
SIZES=dict(pre=18,early=5,mature=20,settled=20)
BOOT_SEED=8307831
BOOT_N=20000

def windows(c,meta,T,F):
    d=c['delay'];n=meta['n'];s=c['event_step']
    obs=np.vstack([F[0,1:5],T[:n,37:41]]) # separately aligned measured state targets t_i
    truth=np.vstack([np.full(4,np.nan),T[:n,3:7]]) # offline secondary only; PRE excludes index zero
    R={}
    for name,(a,b) in dict(pre=PRE,early=EARLY,mature=MATURE,settled=SETTLED).items():
        k=np.arange(s+a,s+b)
        if max(k+d)>n or max(k)>=n:
            R[name]=None
            continue
        ta=k+d
        out={'source_steps':k.tolist(),'target_steps':ta.tolist()}
        assert len(k)==SIZES[name] and min(k)>=0 and min(ta)>0
        if name=='pre':assert max(ta)<s
        if name=='mature':assert min(k)>=s+5
        for model,V in [('nominal',F[k,20:24]),('carry',F[k,24:28])]:
            for source,ref in [('measured',obs),('simulator_secondary',truth)]:
                ee=V-ref[ta]
                a=np.rad2deg(ee[:,:2]);v=ee[:,2:]
                out[f'{model}_{source}']={'angle_mae_deg':np.mean(abs(a),axis=0).tolist(),
                    'angle_signed_bias_deg':np.mean(a,axis=0).tolist(),
                    'angle_rmse_deg':np.sqrt(np.mean(a*a,axis=0)).tolist(),
                    'speed_mae_rad_s':np.mean(abs(v),axis=0).tolist()}
        R[name]=out
    return R

def verify_path(c,meta,T,F):
    n=meta['n']; d=c['delay']
    assert meta['exact_replayed_command_rows']==n>0 and T.shape==(200,len(m.COL)) and F.shape==(200,len(FCOL))
    fix=T[:n];s=F[:n]
    assert np.isnan(T[n:]).all() and np.isnan(F[n:]).all()
    assert np.all(fix[:,24]==d) and np.all(fix[:,10]==d)
    assert np.all(fix[:,15]==0.) and np.all(fix[:,21]==0.) # no selector or overtaking
    k=np.arange(n);i=np.maximum(k-d,-1)
    np.testing.assert_array_equal(fix[:,19],i)
    u=fix[:,7:9];v=np.zeros_like(u);v[i>=0]=u[i[i>=0]]
    q.bits(v,fix[:,17:19]);q.bits(u,s[:,12:14])
    q.bits(s[1:,1:5],fix[:-1,37:41]);q.bits(s[1:,0],fix[:-1,0])
    assert np.all(np.abs(u)<=q.CAP)
    for h in range(d):
        issued=k+h-d
        j=np.column_stack([issued,issued])>=0
        expected=np.zeros_like(u);expected[j[:,0]]=u[issued[issued>=0]]
        np.testing.assert_array_equal(s[:,14+h],issued)
        q.bits(s[:,16+2*h:18+2*h],expected)
    for h in range(d,2):
        assert np.all(s[:,14+h]==-999)
        assert np.all(np.isnan(s[:,16+2*h:18+2*h]))
    assert np.isfinite(s[:,20:28]).all()
    if not d:
        q.bits(s[:,20:24],s[:,1:5]);q.bits(s[:,24:28],s[:,20:24])
    if meta['complete']:
        assert n==200 and abs(fix[-1,0]-4.)<1e-10
    assert int(np.sum(fix[:,23]))==meta['n_substeps']
    assert np.all((fix[:,23]>=1)&(fix[:,23]<=10))
    return n

def summarize(R,stage):
    assert len(R)==N[stage]*36
    assert len({r['id'] for r in R})==len(R)
    V={(r['route'],r['pair'],r['delay'],r['group']):r for r in R}
    groups=defaultdict(list)
    for r in R:
        if all(r['data'].values()):
            for w in SIZES:groups[(r['posture'],r['delay'],r['group'],w)].append(r)
    not_complete=[r['id'] for r in R if not r['complete']]
    lacks=[r['id'] for r in R if not all(r['data'].values())]
    L=[r for r in R if r['posture']=='gravity-loaded' and r['group']=='load-step' and r['delay']==2 and all(r['data'].values())]
    base=lambda r:V[r['route'],r['pair'],r['delay'],'no-change']
    def gain(r,w='mature',a=1,ref='measured'):
        G=r['data'][w]
        return G[f'nominal_{ref}']['angle_mae_deg'][a]-G[f'carry_{ref}']['angle_mae_deg'][a]
    def bias(r,w='mature',a=1,ref='measured'):
        G=r['data'][w]
        return abs(G[f'nominal_{ref}']['angle_signed_bias_deg'][a])-abs(G[f'carry_{ref}']['angle_signed_bias_deg'][a])
    rg=defaultdict(list); table=[]
    for r in L:
        if not all(base(r)['data'].values()):continue
        row=[gain(r),gain(r)-gain(base(r)),bias(r),gain(r,ref='simulator_secondary'),
             r['data']['mature']['nominal_measured']['angle_mae_deg'][1]]
        rg[r['route']].append(row)
    for route,T in sorted(rg.items()):
        table.append({'route':route,'cases':len(T),'means':np.mean(T,axis=0).tolist()})
    X=np.asarray([r['means'] for r in table])
    want=N[stage]//2
    coverage=len(table)==want and all(r['cases']==4 for r in table) and not lacks and not not_complete
    caveat=[]
    out=[]
    for (po,d,kind,w),Z in sorted(groups.items()):
        gate=(d>0 and (kind!='load-step' or w=='pre')) or (d==1 and kind=='load-step')
        u=[{'joint':j+1,'mean_delta_deg':float(-mean(gain(r,w,j) for r in Z)),
            'p95_delta_deg':float(np.quantile([-gain(r,w,j) for r in Z],.95))} for j in (0,1)]
        out.append({'posture':po,'delay_ms':20*d,'condition':kind,'window':w,'n':len(Z),'guard_cell':gate,'axes':u})
        if gate:
            for a in u:
                cap=MAX_D20_LOAD if d==1 and kind=='load-step' else MAX_GUARD
                if a['mean_delta_deg']>cap or a['p95_delta_deg']>MAX_P95:
                    caveat.append(dict(posture=po,delay_ms=20*d,condition=kind,window=w,n=len(Z),**a))
    overview=None
    if len(table):
        A=np.mean(X,axis=0)
        names=('measured_mae_gain_deg','excess_load_vs_sham_deg','abs_signed_bias_reduction_deg','truth_mae_gain_deg','baseline_mae_deg')
        overview=dict(zip(names,A.tolist(),strict=True))
        overview['fraction_gain']=A[0]/A[4] if A[4]>0 else None
        overview['positive_routes']=int(sum(X[:,0]>0))
        M=len(table)
        if M>1:
            Q=np.asarray([np.mean(np.delete(X,i,axis=0),axis=0) for i in range(M)])
            I=np.random.default_rng(BOOT_SEED).integers(M,size=(BOOT_N,M))
            boot=np.mean(X[I],axis=1)
            overview['route97p5']={j:np.quantile(boot[:,i],[.0125,.9875]).tolist() for i,j in enumerate(names[:2])}
            overview['leave_one_route']={j:[float(min(Q[:,i])),float(max(Q[:,i]))] for i,j in enumerate(names[:2])}
    def passed(o):
        return o is not None and coverage and o['measured_mae_gain_deg']>=MIN_GAIN and o['fraction_gain']>=MIN_FRACTION and (
            o['excess_load_vs_sham_deg']>=MIN_SPECIFIC and o['abs_signed_bias_reduction_deg']>0 and o['truth_mae_gain_deg']>0
            and o['positive_routes']>=(want*3+3)//4 and not caveat)
    good=passed(overview)
    reliable=bool(good and stage=='test' and all(v[0]>0 for v in overview['route97p5'].values())
                  and all(v[0]>0 for v in overview['leave_one_route'].values()))
    return dict(stage=stage,no_alternative_controls_applied=True,physical_rows=len(R),complete=len(R)-len(not_complete),
                incomplete=not_complete,missing_windows=lacks,primary_coverage=coverage,gravity_loaded_routes=len(table),
                primary_route_table=table,primary=overview,guard_failures=caveat,all_cells=out,
                development_qualifies_for_fresh_shadow_only=bool(stage=='dev' and good),
                heldout_support_for_shadow_mechanism_only=reliable)
