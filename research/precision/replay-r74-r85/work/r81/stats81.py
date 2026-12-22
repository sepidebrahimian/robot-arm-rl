"""Frozen selection and statistics shared by the R81 lock and read-only audit."""
from collections import defaultdict,Counter
from statistics import mean
import numpy as np
import plan

WINDOW={'late':'late','full':'rmse'}
GROUPS=('changed','sham0','shamL')
EFFORT=('command_effort_Nm2_s','delivered_effort_Nm2_s')
DOSE=('command_dose_Nm2_s','delivered_dose_Nm2_s')
RL=tuple(f'RL{s}' for s in plan.SEEDS)
def group(r):return r['plant'] if r['plant'] in ('sham0','shamL') else 'changed'
def err(r,w,j):return float((r[WINDOW[w]] if r['complete'] and r[WINDOW[w]] is not None else [20.,20.])[j])
def floatmean(x):
    v=list(x)
    assert v
    return float(mean(v))

def banks(rows):
    by=defaultdict(list)
    for r in rows:by[r['arm']].append(r)
    shape=lambda z:{(r['case_id'],r['actuator_level_offline_only']) for r in z}
    keys=shape(next(iter(by.values())))
    assert all(len(q)==len(keys)==len(shape(q)) and shape(q)==keys for q in by.values())
    synth=[]
    for cid,profile in sorted(keys):
        pack=[next(r for r in by[k] if r['case_id']==cid and r['actuator_level_offline_only']==profile) for k in RL]
        a=pack[0].copy()
        a['arm']='RLmean';a['complete']=all(r['complete'] for r in pack)
        for w,k in WINDOW.items():a[k]=[floatmean(err(r,w,j) for r in pack) for j in (0,1)]
        for field in EFFORT+DOSE+('mean_abs_delta_command_Nm','sumsq_delta_command_Nm2'):
            a[field]=[floatmean(r[field][j] for r in pack) for j in (0,1)]
        for f in ('finish_band','sustained'):a[f]=floatmean(r[f] for r in pack)
        # Metrics above are already failure-penalized; keep original all-complete flag separately.
        a['complete_flag_all_fixed_actors']=bool(a['complete'])
        a['complete']=True
        synth.append(a)
    by['RLmean']=synth
    return by

def dev_objective(R):
    m={g:{w:floatmean(err(r,w,1) for r in R if group(r)==g) for w in WINDOW} for g in GROUPS}
    return floatmean(m[g][w] for g in GROUPS for w in WINDOW),m

def compare(A,B):
    scopes=defaultdict(lambda:[[],[]])
    for i,rs in enumerate((A,B)):
        for r in rs:
            rt=r['independent_route'];p=r['actuator_level_offline_only']
            scopes[rt,p,group(r)][i].append(r)
    assert all(len(x)>0 and len(x)==len(y) for x,y in scopes.values())
    risks=[];route_e=[]
    for (rt,p,g),(x,y) in sorted(scopes.items()):
        K={'route':rt,'profile':p,'group':g}
        if g=='changed':
            for flag in ('finish_band','sustained'):
                av=floatmean(r[flag] for r in x);bv=floatmean(r[flag] for r in y)
                if av<max(.75,bv-.10):
                    risks.append(K|dict(guard=flag,candidate=av,comparator=bv,minimum=max(.75,bv-.10)))
            for w in WINDOW:
                gap=floatmean(err(r,w,0) for r in x)-floatmean(err(r,w,0) for r in y)
                if gap>plan.SHOULDER_DEV_TOL_DEG:risks.append(K|dict(guard=f'{w}-J1',difference=gap))
        else:
            for j in (0,1):
                for w in WINDOW:
                    gap=floatmean(err(r,w,j) for r in x)-floatmean(err(r,w,j) for r in y)
                    if gap>plan.NONLEARNED_GUARD_TOL_DEG:risks.append(K|dict(guard=f'{w}-J{j+1}',difference=gap))
        if any(not r.get('complete_flag_all_fixed_actors',r['complete']) for r in x):
            risks.append(K|dict(guard='incomplete_solver'))
        E={}
        for field in EFFORT:
            av=floatmean(sum(r[field]) for r in x);bv=floatmean(sum(r[field]) for r in y)
            E[field]={'candidate':av,'comparator':bv,'ratio':av/bv if bv>0. else None}
            lim=plan.EFFORT_RATIO*bv+plan.ROUTE_FLOOR_NM2_S
            if av>lim:risks.append(K|dict(guard=field,candidate=av,comparator=bv,limit=lim))
        for j in (0,1):
            av=floatmean(r['mean_abs_delta_command_Nm'][j] for r in x);bv=floatmean(r['mean_abs_delta_command_Nm'][j] for r in y)
            lim=plan.EFFORT_RATIO*bv+plan.CONTACT_CHATTER_FLOOR_NM
            E[f'chatter_J{j+1}']={'candidate':av,'comparator':bv,'ratio':av/bv if bv>0. else None}
            if av>lim:risks.append(K|dict(guard=f'chatter-J{j+1}',candidate=av,comparator=bv,limit=lim))
        route_e.append(K|E)
    return risks,route_e

def dose(A,B):
    cells=defaultdict(lambda:[[],[]])
    for i,rs in enumerate((A,B)):
        for r in rs:cells[r['actuator_level_offline_only'],r['posture']][i].append(r)
    assert len(cells)==8
    out=[]
    for (p,g),(a,b) in sorted(cells.items()):
        assert len(a)==len(b)>0
        for d in DOSE:
            x=floatmean(sum(r[d]) for r in a);y=floatmean(sum(r[d]) for r in b)
            allow=max(plan.DOSE_ABS_FLOOR_NM2_S,plan.DOSE_REL_TOL*y)
            out.append(dict(profile=p,posture=g,metric=d,proposed=x,RLmean=y,ratio=x/y if y else None,
                            standardized_error=abs(x-y)/allow,match=abs(x-y)<=allow))
    return dict(cells=out,all_match=all(r['match'] for r in out),worst=max(r['standardized_error'] for r in out),
                average=floatmean(r['standardized_error'] for r in out))

def selection(rows):
    by=banks(rows)
    assert len(by['R65'])==128*4 and len({r['independent_route'] for r in by['R65']})==8
    dob=[];prop=[]
    for arm in sorted(plan.DOB):
        ob,m=dev_objective(by[arm])
        guards,_=compare(by[arm],by['RLmean'])
        dob.append(dict(arm=arm,values=plan.DOB[arm],objective_deg=ob,metric_by_window_group=m,eligible=not guards,guards=guards))
    for arm in sorted(plan.PROPOSALS):
        ob,m=dev_objective(by[arm]);dm=dose(by[arm],by['RLmean'])
        guards,_=compare(by[arm],by['RLmean'])
        prop.append(dict(arm=arm,values=plan.PROPOSALS[arm],objective_deg=ob,metric_by_window_group=m,dose=dm,guards=guards))
    key=lambda r:(round(r['objective_deg'],12),r['arm'])
    classical_best=min(dob,key=key)['arm']
    classical_eligible=min([d for d in dob if d['eligible']],key=key,default={'arm':None})['arm']
    best_simple=min(prop,key=key)['arm']
    best_pd=min((v for v in prop if v['arm'].startswith('pd')),key=key)['arm']
    dose_key=lambda q:(not q['dose']['all_match'],q['dose']['worst'],q['dose']['average'],*key(q))
    matched=min(prop,key=dose_key)
    return {'roles':{'classical':{'full_gain':plan.FULL_GAIN,'best_error':classical_best,'guard_eligible':classical_eligible},
            'proposal':{'sign':plan.SIGN_BASE,'pd':best_pd,'best_error':best_simple,'dose':matched['arm']}},
            'dose_matched_in_all_dev_profiles_postures':matched['dose']['all_match'],
            'dev_scope':{'routes':8,'cases':128,'profiles':4,'no_test_outcomes':True},'dob_grid_complete':dob,'one_proposal_grid_complete':prop}

def contrasts(A,B,n_expected=12):
    X={(r['case_id'],r['actuator_level_offline_only']):r for r in A if group(r)=='changed'}
    Y={(r['case_id'],r['actuator_level_offline_only']):r for r in B if group(r)=='changed'}
    assert X.keys()==Y.keys()
    Q=defaultdict(list);kinds={}
    for k in X:
        a,b=X[k],Y[k]
        assert a['independent_route']==b['independent_route']
        unit=(a['posture'],a['independent_route'])
        kinds[unit]=a['route_kind'];assert a['route_kind']==b['route_kind']
        Q[unit].append(np.array([err(a,w,1)-err(b,w,1) for w in ('late','full')]))
    ids=sorted(Q)
    assert len(ids)==n_expected
    v=np.asarray([np.mean(Q[k],axis=0) for k in ids])
    assert np.all(np.isfinite(v))
    rr=np.random.default_rng(plan.BOOT_SEED)
    parts=[]
    for p in sorted({i[0] for i in ids}):
        vals=v[[j for j,k in enumerate(ids) if k[0]==p]]
        assert len(vals)==n_expected//2
        parts.append(vals[rr.integers(len(vals),size=(plan.BOOTS,len(vals)))].sum(axis=1))
    u=np.sum(parts,axis=0)/len(ids)
    loo=np.stack([np.mean(np.delete(v,i,axis=0),axis=0) for i in range(len(v))])
    result={}
    for j,w in enumerate(('late','full')):
        result[w]=dict(mean_deg=float(np.mean(v[:,j])),
            percentile95_deg=np.quantile(u[:,j],[.025,.975]).tolist(),
            simultaneous98p75_marginal_deg=np.quantile(u[:,j],[.00625,.99375]).tolist(),
            leave_one_route_out_range_deg=[float(min(loo[:,j])),float(max(loo[:,j]))],
            descriptive_by_reference_family={s:floatmean(v[i,j] for i,k in enumerate(ids) if kinds[k]==s) for s in sorted(set(kinds.values()))},
            descriptive_by_posture={s:floatmean(v[i,j] for i,k in enumerate(ids) if k[0]==s) for s in sorted({k[0] for k in ids})},
            routing_values=[dict(route=k[1],posture=k[0],shape=kinds[k],cases_profiles=len(Q[k]),difference_deg=float(v[i,j])) for i,k in enumerate(ids)])
    return result
