"""Visualization and immutable recovery archive; no new plant dynamics."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from run_r86 import (P,D,W,sha,load,save,zipfiles,ASSET)
from controller86 import ARMS

S=load(D/'R86-summary.json')
G=load(D/'R86-audit.json')
M=S['signed_factorial_primary']
names=['Original','Filter 80 ms','Reset only','Reset + filter','Privileged']
colors=['#64748b','#0e7490','#1d4ed8','#107569','#946c22']
rc={'font.family':'DejaVu Sans','axes.titlesize':13,'axes.labelsize':10,'xtick.labelsize':9,
    'ytick.labelsize':9,'figure.facecolor':'white','savefig.facecolor':'white',
    'text.color':'#122235','axes.labelcolor':'#25344a','axes.edgecolor':'#b7c8d6',
    'axes.facecolor':'#f8fbff','legend.fontsize':9}
plt.rcParams.update(rc)
def target(save_as):
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.7),gridspec_kw={'width_ratios':[1.4,1]},layout='constrained')
    B=ax[0];L=ax[1];keys=['d0_late','d40_full','d40_late'];loc=np.arange(3)
    for i,arm in enumerate(ARMS):
        B.bar(loc+(i-2)*.15,[M[k]['mean_rmse_deg'][arm] for k in keys],.14,label=names[i],color=colors[i],alpha=.85)
    B.set_xticks(loc,['0 ms late','40 ms full','40 ms late'])
    B.set_ylabel('Elbow tracking RMSE (deg)');B.set_title('Paired payload-addition cases'); B.grid(axis='y',alpha=.25)
    B.legend(ncol=2,loc='upper left',frameon=False)
    for i,k in enumerate(keys):
        E=M[k]['reset_gain'];x=E['mean'];lo,hi=E['route_paired_97p5_interval_deg'];h=E['weakest_required_lower_bound_deg']
        L.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',color=colors[2],capsize=4,lw=2)
        L.scatter(h,i,marker='|',s=270,color='#da633a',linewidths=2.5)
    L.axvline(0,color='#9daab7',linewidth=1)
    L.set_yticks(loc,['0 ms late','40 ms full','40 ms late']);L.grid(axis='x',alpha=.25)
    L.set_xlabel('Reset improvement in degrees (97.5% paired route interval)');L.set_title('Reset effect and registered minima')
    L.legend(handles=[plt.Line2D([0],[0],marker='|',ls='',color='#da633a',markersize=13,label='Required lower bound')],
             frameon=False,loc='lower right')
    fig.suptitle('R86 / Known constant latency · gravity-loaded trajectories',fontsize=16,fontweight='bold')
    for ext in ('png','svg'):fig.savefig(D/f'{save_as}.{ext}',dpi=150)
    plt.close(fig)
def guard_grid(save_as):
    modes=['terminal','tracking','hardware proxy','solver']
    A=np.zeros((4,4),int);B=A.copy()
    for i,arm in enumerate(ARMS[1:]):
        for obj,arr in (('primary_absolute_floor_guard_failures',A),('sensitivity_relative_only_failures',B)):
            for f in S['guard_comparisons'][arm][obj]:
                r=f['rule']
                col=0 if r.startswith('terminal') else 1 if r.startswith(('joint-tracking','unload-non-reversal')) else 3 if r.startswith('incomplete') else 2
                arr[i,col]+=1
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained')
    lim=max(1,A.max(),B.max())
    for ax,Z,title in zip(axs,[A,B],['Registered absolute + relative terminal floor','Relative terminal sensitivity only'],strict=True):
        ax.imshow(np.sqrt(Z),vmin=0,vmax=lim**.5,cmap='Blues',aspect='auto')
        ax.set_xticks(np.arange(len(modes)),modes,rotation=16)
        ax.set_yticks(np.arange(4),names[1:]);ax.set_title(title,pad=12)
        for i,k in np.ndindex(Z.shape):ax.text(k,i,Z[i,k],ha='center',va='center',color='white' if Z[i,k]>.43*lim else '#163044',fontweight='bold')
    fig.suptitle('R86 / Guard flags by type (oracle is descriptive)',fontsize=16,fontweight='bold')
    for ext in ('png','svg'):fig.savefig(D/f'{save_as}.{ext}',dpi=150)
    plt.close(fig)

def print_ledger():
    print('MILESTONE',S['attempts'],S['completed'],S['physical_holds'],S['actual_physical_substeps'])
    for k,i in M.items():
        print('PRIMARY',k,i['mean_rmse_deg'],i['reset_gain'],i['filter_gain']['mean'],i['gain_interaction']['mean'])
    for k,i in S['guard_comparisons'].items():
        print('GATE',k,'abs',len(i['primary_absolute_floor_guard_failures']),'relative',len(i['sensitivity_relative_only_failures']),i['class_counts'],'op',i['operational_pass'],'sens',i['relative_only_sensitivity_pass'])
        print('WORST',k,sorted(i['primary_absolute_floor_guard_failures'],key=lambda x:x['threshold_excess_pct'] or 0,reverse=True)[:3])
    for row in S['reset_timing_and_load_progress']:
        if row['posture']=='gravity-loaded' and row['delay_ms']==0 and row['arm'] in ('original','reset','reset_filter80'):
            print('DIAG',row)
    print('ACCEPT',S['registered_reset_attribution_gate'],S['operational_candidate'])

def archive():
    # Keep both the compact reader pack and bounded-download independent route groups.
    report=P/'R86-report.fa.md';assert report.exists()
    diag=(D/'R86-summary.json',D/'R86-audit.json',D/'R86-rollouts.csv')
    plots=[D/f'R86-{s}.{e}' for s in ('factorial','guards') for e in ('png','svg')]
    locks=[D/f for f in ('frozen.json','fixture-lock.json','test-lock.json','lock-durable-receipt.json','fit-durable-receipt.json','test-fits.json')]
    core=[P/n for n in ('R86-protocol-frozen.zip','R86-runtime-pinned.zip','R86-test-locked.zip','R86-test-shared-fit.zip')]
    A=zipfiles(P/'R86-results-and-replay.zip',[(f,'run/'+f.name) for f in (*diag,*plots,*locks)]+
               [(f,f.name) for f in (report,P/'REPLAY.md',P/'report86.py',P/'write_fa86.py',*core)])
    group=[]
    for group_name,ids in [('00-to-05',range(6)),('06-to-11',range(6,12))]:
        inp=[P/f'R86-test-block-{i:02d}.zip' for i in ids]
        target=P/f'R86-raw-routes-{group_name}.zip'
        if target.exists():
            from hashlib import sha256
            from zipfile import ZipFile
            with ZipFile(target) as z:
                assert z.testzip() is None
                assert z.namelist()==['raw/'+x.name for x in inp]
                assert all(sha256(z.read('raw/'+x.name)).hexdigest()==sha(x) for x in inp)
            group.append(dict(name=target.name,bytes=target.stat().st_size,sha256=sha(target)))
        else:
            group.append(zipfiles(target,[(x,'raw/'+x.name) for x in inp]))
    prov=dict(durable_archive_phase='archival-not-new-scoring',frozen_design_sha=sha(D/'frozen.json'),
              private_audit_sha=sha(D/'R86-audit.json'),private_summary_sha=sha(D/'R86-summary.json'),
              compact_replay=A,route_packages=group,actual_source_anchors=ASSET,
              raw_shards=G['checked_archive_parts'],warn_no_new_training_or_r87=True)
    save(P/'R86-durable-archive-manifest.json',prov)
    print('ARCHIVES',A,group,sha(P/'R86-durable-archive-manifest.json'),flush=True)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='archive': archive()
    else:
        target('R86-factorial')
        guard_grid('R86-guards')
        print_ledger()

