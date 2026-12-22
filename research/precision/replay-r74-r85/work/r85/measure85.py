"""Preregistered R85 metrics and gate. No scoring condition is fed to the policy."""
from collections import defaultdict, Counter
from statistics import mean
import numpy as np
from predict85 import q, m, DT, CAP, ARM_A, ARM_B, REFERENCE, roles, R83
from bank85 import N, GROUPS

MIN_ABS=.05
MIN_FRACTION=.10
MAX_HARM=.10
MAX_P95_HARM=.25
MARGIN_END=.05
RES_MULT=1.10
RES_FLOOR=.12        # N^2 m^2 s, separately by joint and issued/delivered signal
CHATTER_FLOOR=.006   # N m per hold difference
RATE_FLOOR=.30       # N m/s
NEAR_CAP_FLOOR=.05   # fraction
END_FRAC=.75
OBS_BAND=.75
WINDOWS=('early','late','full')
BOOT_N=20000
BOOT_SEED=85005269
SPEED_LIMIT=float(q.plant_env.SPEED_LIMIT_RAD_S)
ANGLE_LIMIT=float(q.plant_env.ANGLE_LIMIT_RAD)

def highband(u):
    # Descriptive, not a gate. 50-Hz hold sequence; mean-removed DFT, no zero padding.
    if len(u)<12:return np.zeros(2,dtype=float)
    N=len(u);f=np.fft.rfftfreq(N,d=DT)
    A=np.abs(np.fft.rfft(u-u.mean(axis=0),axis=0))**2/N**2
    mult=np.full(len(f),2.);mult[0]=1.
    if N%2==0:mult[-1]=1.
    use=(f>=10.-1e-12)&(f<=25.+1e-12)
    return np.sum(A[use]*mult[use,None],axis=0)

def metrics(c,meta,T):
    n=meta['steps'];v=T[:n];s=c['event_step'];k=np.arange(n)
    e=np.rad2deg(v[:,1:3])
    B={'early':(k>=s)&(k<s+15),'late':(k>=s+15)&(k<s+35),'full':k>=0}
    out={};full_counts={'early':15,'late':20,'full':200}
    for w,ix in B.items():
        a=e[ix]
        out[w]={'sample_count':len(a),'window_complete':len(a)==full_counts[w],
                'rmse_deg':np.sqrt(np.mean(a*a,axis=0)).tolist() if len(a) else None,
                'p95_abs_deg':np.quantile(abs(a),.95,axis=0).tolist() if len(a) else None,
                'max_abs_deg':np.max(abs(a),axis=0).tolist() if len(a) else None}
    end=v[:,0]>=3.80-1e-10
    last=e[end]
    D=v[:,9:10]
    K={}
    for name,u in (('issued',v[:,7:9]),('delivered',v[:,17:19])):
        dU=np.diff(u,axis=0);DU=abs(dU) if len(dU) else np.zeros((1,2))
        K[name]={'effort_N2m2s':np.sum(D*u*u,axis=0).tolist(),
                 'chatter_Nm_per_hold':np.mean(DU,axis=0).tolist(),
                 'p95_rate_Nm_per_s':np.quantile(DU/DT,.95,axis=0).tolist(),
                 'maximum_rate_Nm_per_s':np.max(DU/DT,axis=0).tolist(),
                 'peak_abs_Nm':np.max(abs(u),axis=0).tolist(),
                 'near_cap_fraction':np.mean(abs(u)>=.99*CAP,axis=0).tolist(),
                 'bandpower_10_25_Hz_N2m2':highband(u[v[:,0]>=.60-1e-12]).tolist()}
    return dict(windows=out,terminal_band=bool(end.sum()==11 and np.max(abs(last))<=OBS_BAND+1e-12),
                terminal_abs_peak_deg=np.max(abs(last),axis=0).tolist() if len(last)==11 else None,
                near_final_10_hold_band=bool(sum(B['late'])==20 and np.max(abs(e[(k>=s+25)&(k<s+35)]))<=OBS_BAND+1e-12),
                tracking_peak_deg=np.max(abs(e),axis=0).tolist(),
                physical_speed_peak_rad_s=np.max(abs(v[:,5:7]),axis=0).tolist(),controls=K)

def validate(c,M,T,recompute_reference=False):
    n=M['steps'];t=T[:n];d=c['delay'];k=np.arange(n)
    assert 0<n<=200 and T.shape==(200,len(m.COL)) and np.isnan(T[n:]).all()
    assert M['physical_compensation_unfiltered'] and (M['filtered_virtual_deficit']==(M['arm']==ARM_B))
    assert M['only_upstream_torque_and_measurement_inference'] and not M['privileged_applied_receipt'] and not M['privileged_current_issue_metadata']
    assert np.isfinite(t[:,:11]).all() and np.isfinite(t[:,14:25]).all() and np.isfinite(t[:,37:43]).all()
    assert np.all(t[:,24]==d) and np.all(t[:,10]==d)
    assert np.all(t[:,15]==0.) and np.all(t[:,21]==0.) # no selection or overtaking
    i=np.maximum(k-d,-1)
    np.testing.assert_array_equal(t[:,19],i)
    u=t[:,7:9];v=np.zeros_like(u);v[i>=0]=u[i[i>=0]]
    q.bits(v,t[:,17:19]);np.testing.assert_array_equal(t[:,42],np.where(i>=0,k-i,-1))
    assert np.all(abs(u)<=CAP+1e-12) and np.all(abs(v)<=CAP+1e-12)
    sub=t[:,23]
    assert np.all(sub==np.rint(sub)) and np.all((sub>=1)&(sub<=10)) and int(np.sum(sub))==M['n_substeps']
    np.testing.assert_allclose(sub*.002,t[:,9],rtol=0.,atol=2e-15)
    if M['complete']:
        assert n==200 and int(sum(sub))==2000 and abs(t[-1,0]-4.)<1e-10 and M['end_reason']=='time_limit'
        assert np.all(abs(t[:,5:7])<=SPEED_LIMIT) and np.all(abs(t[:,3:5])<=ANGLE_LIMIT)
    else:
        assert M['end_reason'] in ('speed_limit','angle_limit')
    if recompute_reference:
        pr=R83.Path81(c['route'])
        target=np.asarray([pr.at(v)[0] for v in t[:,0]])
        q.bits(target-t[:,3:5],t[:,1:3])
    return n

def R(row,window,j):
    v=row['quality']['windows'][window]['rmse_deg']
    return float(v[j]) if v is not None and row['quality']['windows'][window]['window_complete'] and row['complete'] else 20.
def aggregate(P):
    K={}
    for arm in (ARM_A,ARM_B,REFERENCE):
        V=[r for r in P if r['arm']==arm]
        if not V:continue
        sizes={w:[R(r,w,j) for r in V] for w in WINDOWS for j in (0,1)}
        T={}
        for w in WINDOWS:
            T[w]=[dict(mean=float(mean(a)),p95=float(np.quantile(a,.95)),maximum=max(a)) for a in ([R(r,w,j) for r in V] for j in (0,1))]
        K[arm]=dict(attempts=len(V),complete=sum(r['complete'] for r in V),terminal_band_pass=sum(r['quality']['terminal_band'] for r in V),
                    terminal_band_fraction=mean(r['quality']['terminal_band'] for r in V),
                    physical_stop_counts=dict(Counter(r['end_reason'] for r in V if not r['complete'])),
                    window_by_joint=T,speed_max_rad_s=np.max([r['quality']['physical_speed_peak_rad_s'] for r in V],axis=0).tolist(),
                    control={m:{k:np.mean([r['quality']['controls'][m][k] for r in V],axis=0).tolist() for k in V[0]['quality']['controls'][m]}
                             for m in ('issued','delivered')})
    return K

def check_cell(pa,po,d,kind):
    # Report every individual cell separately. The two A/B arms are the only gate.
    n=len(pa);B,A=zip(*pa,strict=True)  # tuple is (unchanged, carried)
    G=[];same=aggregate([z for p in pa for z in p])
    K=dict(posture=po,physical_delay_ms=20*d,group=kind,matched_cases=n)
    def fail(where,val,limit,rule):
        G.append(K|dict(rule=where,observed=float(val),limit=float(limit),comparison=rule))
    t=(po=='gravity-loaded' and d==2 and kind=='tip-up')
    for w in WINDOWS:
        for j in (0,1):
            # Early J2 for the expected target d40 is descriptive; J1 is protected independently.
            if t and j==1:continue
            delta=np.array([R(y,w,j)-R(x,w,j) for x,y in pa])
            mean_d,p95=float(np.mean(delta)),float(np.quantile(delta,.95))
            note='unload-non-reversal' if kind=='tip-down' else 'joint-tracking'
            if mean_d>MAX_HARM:fail(f'{note}:{w}:J{j+1}:mean',mean_d,MAX_HARM,'upper')
            if p95>MAX_P95_HARM:fail(f'{note}:{w}:J{j+1}:p95_paired_worsening',p95,MAX_P95_HARM,'upper')
    cand=same[ARM_B];base=same[ARM_A]
    if not all(r['complete'] for r in A):fail('incomplete-carried',n-cand['complete'],0.,'upper')
    if not all(r['complete'] for r in B):fail('incomplete-unchanged',n-base['complete'],0.,'upper')
    frac=cand['terminal_band_fraction'];end=max(END_FRAC,base['terminal_band_fraction']-MARGIN_END)
    if frac<end:fail('terminal-band',frac,end,'lower')
    for sig in ('issued','delivered'):
        for field,floor,mult in (('effort_N2m2s',RES_FLOOR,RES_MULT),('chatter_Nm_per_hold',CHATTER_FLOOR,RES_MULT),
            ('p95_rate_Nm_per_s',RATE_FLOOR,RES_MULT),('near_cap_fraction',NEAR_CAP_FLOOR,1.)):
            u,v=cand['control'][sig][field],base['control'][sig][field]
            for j in (0,1):
                lim=v[j]*mult+floor
                if u[j]>lim:fail(f'{sig}:{field}:J{j+1}',u[j],lim,'upper')
    return K|{'native_vs_filtered':same,'guard_failures':G}

def frequency_compare(rows):
    # Aggregate equal matched count within fixed d across both unchanged and viscosity controls.
    measurements=[]
    for d in (0,1,2):
        Q=[r for r in rows if r['known_physical_constant_d']==d and r['group'] in ('sham0','shamL','visc0','viscL')]
        assert Q and len({r['arm'] for r in Q})==3
        tab=aggregate(Q)
        comp={}
        for sig in ('issued','delivered'):
            V=[]
            for j in (0,1):
                row={}
                for k in ('bandpower_10_25_Hz_N2m2','chatter_Nm_per_hold','p95_rate_Nm_per_s','effort_N2m2s'):
                    a,b,u=(tab[s]['control'][sig][k][j] for s in (ARM_A,ARM_B,REFERENCE))
                    row[k]=dict(original=a,unfiltered=u,filtered=b,filtered_reduction_vs_unfiltered_fraction=(u-b)/u if u>0 else None)
                V.append(row)
            comp[sig]=V
        q=comp['issued']
        declared=bool(d>0 and all(r['bandpower_10_25_Hz_N2m2']['filtered_reduction_vs_unfiltered_fraction']>=.10
                                  and r['p95_rate_Nm_per_s']['filtered_reduction_vs_unfiltered_fraction']>=.05 for r in q))
        measurements.append(dict(physical_delay_ms=20*d,conditions='all shams and viscosity-only (both initial loads/postures)',
             scope='mechanism description; not classical gate and no optimisation',groups=comp,
             predeclared_suppression_vs_unfiltered_both_issued_axes=declared))
    return measurements

def summarize(rows,stage,parity):
    assert len(rows)==216*N[stage]
    raw=defaultdict(list)
    for r in rows:raw[r['case_id']].append(r)
    assert len(raw)==72*N[stage]
    cells=defaultdict(list);RR=defaultdict(list);Ctx=defaultdict(list)
    for k,L in raw.items():
        by={r['arm']:r for r in L};b=by[ARM_A];a=by[ARM_B]
        assert set(by)==set(roles({'delay':b['known_physical_constant_d']})) and len(by)==len(L)
        po,d,group=b['posture'],b['known_physical_constant_d'],b['group']
        key=(po,d,group)
        cells[key].append((b,a))
        if REFERENCE in by:Ctx[key].append(by[REFERENCE])
        if key==('gravity-loaded',2,'tip-up'):
            RR[b['route']].append((b,a,by[REFERENCE]))
    assert len(cells)==36 and {len(v) for v in cells.values()}=={2*N[stage]}
    tab=[check_cell(v,*key) for key,v in sorted(cells.items())]
    guard=[z for t in tab for z in t['guard_failures']]
    X=[]; route=[]
    for name,Z in sorted(RR.items()):
        assert len(Z)==4
        U=np.array([[R(b,w,1) for w in ('full','late')]+[R(a,w,1) for w in ('full','late')]+[R(c,w,1) for w in ('full','late')]
                    for b,a,c in Z])
        U=U.mean(axis=0)
        X.append(U)
        route.append(dict(route=name,n=len(Z),full_original=float(U[0]),late_original=float(U[1]),full_carry=float(U[2]),late_carry=float(U[3]),
            full_context=float(U[4]),late_context=float(U[5]),full_gain=float(U[0]-U[2]),late_gain=float(U[1]-U[3])))
    Z=np.asarray(X);n=len(Z)
    assert n==N[stage]//2
    contrast=Z[:,:2]-Z[:,2:4]
    expected_positive=(n*3+3)//4
    positive=int(np.sum(np.all(contrast>0,axis=1)))
    idx=np.random.default_rng(BOOT_SEED).integers(n,size=(BOOT_N,n))
    Q=np.mean(contrast[idx],axis=1)
    loo=np.stack([np.mean(np.delete(contrast,j,axis=0),axis=0) for j in range(n)]) if n>1 else contrast.copy()
    p={}
    for j,w in enumerate(('full','late')):
        b,a,h=(float(Z[:,j+k].mean()) for k in (0,2,4))
        delta=b-a; frac=delta/b if b>0 else None
        p[w]=dict(original=b,carry=a,unfiltered_virtual_deficit_context=h,paired_improvement_deg=delta,relative_improvement=frac,
            practical=frac is not None and delta>=MIN_ABS and frac>=MIN_FRACTION,
            paired_route_97p5=np.quantile(Q[:,j],[.0125,.9875]).tolist(),
            leave_one_route_out=[float(min(loo[:,j])),float(max(loo[:,j]))])
    nonrev=[r for r in guard if r['rule'].startswith('unload-non-reversal')]
    physical={'cases':len(raw),'rows':len(rows),'complete':sum(r['complete'] for r in rows),
              'physics_holds':sum(r['steps'] for r in rows),'physics_substeps':sum(r['n_substeps'] for r in rows),
              'stop_reasons':dict(Counter(r['end_reason'] for r in rows if not r['complete']))}
    supported=all(r['practical'] for r in p.values()) and not guard and positive>=expected_positive and parity['qualified']
    pass_test=bool(stage=='test' and supported and all(r['paired_route_97p5'][0]>0 and r['leave_one_route_out'][0]>0 for r in p.values()))
    return dict(phase=stage,physical=physical,primary=p,primary_route_table=route,positive_primary_routes_both_windows=positive,
                independent_primary_route_count=n,minimum_positive_primary_route_count=expected_positive,paired_guard_cells=tab,
                all_guard_failures=guard,unloading_non_reversal_guard_failures=nonrev,
                mechanism_frequency_comparison=frequency_compare(rows),
                context_only=[{'posture':k[0],'physical_delay_ms':20*k[1],'group':k[2],'unfiltered_virtual_deficit_context':aggregate(v)[REFERENCE]}
                              for k,v in sorted(Ctx.items())],
                no_training=True,unknown_delay_solution_tested=False,development_eligible_for_fresh_test=bool(stage=='dev' and supported),
                heldout_closed_loop_gate=pass_test)
