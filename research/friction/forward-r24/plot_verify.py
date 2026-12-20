"""Audit output structure and create editable SVG and PNG scientific figure."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

a=argparse.ArgumentParser();a.add_argument('run',type=Path);z=a.parse_args().run
def read(n):return list(csv.DictReader((z/n).open()))
d=read('design.csv');h=read('heldout_recovery.csv')
assert len(d)==60 and len(h)==4320
labs=('random','optimized')
rows={m:[x for x in d if x['method']==m] for m in labs}
for i,(r,o) in enumerate(zip(*rows.values())):
    assert r['pair']==o['pair']==str(i)
    for s in (r,o):
        for j in ('1','2'):
            assert abs(float(s[f'peak_speed{j}_rad_s'])-1)<1e-12
            assert float(s[f'excursion{j}_rad'])<=.45
            assert float(s[f'peak_acc{j}_rad_s2'])<=6.2
    for j in ('1','2'):
        for p,q in [(f'excursion{j}_rad',.055),(f'rms_speed{j}_rad_s',.035),(f'rms_acc{j}_rad_s2',.30)]:
            assert abs(float(r[p])-float(o[p]))<=q+1e-12
    assert (float(o['normalized_cond'])<=float(r['normalized_cond'])+1e-12)
assert all(float(x['normalized_parameter_rmse'])<1e-10 for x in h if x['noise_sd_nm']=='0.0')
fig,axs=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
col=('#34495F','#16827C')
def show(ax,b,labels,ylabel,title):
    for left,right in zip(*b):
        ax.plot([0,1],[left,right],color='#C8D4E1',linewidth=.75,zorder=1)
    for i,series in enumerate(b):
        ax.scatter(np.repeat(i,len(series)),series,s=11,c=col[i],alpha=.68,zorder=2)
        ax.scatter(i,np.median(series),s=70,marker='D',c=col[i],edgecolor='white',linewidth=.9,zorder=3)
    ax.set_xticks(range(2),labels);ax.set_title(title,loc='left',fontweight='bold',fontsize=10)
    ax.set_ylabel(ylabel);ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.2)
show(axs[0],[[float(x['normalized_cond']) for x in rows[m]] for m in labs],['Random','Optimized'],'Column-normalized condition','A  Design geometry')
for ax,key,label,title in zip(axs[1:],('normalized_parameter_rmse','holdout_torque_rmse_nm'),('Normalized parameter RMSE','RMSE (N m)'),'B  Parameter recovery|C  New-trace torque prediction'.split('|')):
    by=[]
    for m in labs:
        by.append([np.mean([float(x[key]) for x in h if x['method']==m and x['noise_sd_nm']=='0.06' and x['pair']==str(j)]) for j in range(30)])
    show(ax,by,['Random','Optimized'],label,title)
fig.suptitle('R24   Bounded Fourier excitation | Oracle rigid-body subtraction, synthetic torque noise σ = 0.06 N m',fontsize=11)
fig.savefig(z/'R24_fourier_recovery.png',dpi=300)
fig.savefig(z/'R24_fourier_recovery.svg')
print('Verified budgets, pairing, nested viscous recovery and noiseless recovery; plotted 30 paired designs.')
