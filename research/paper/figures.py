"""Generate manuscript-development figures directly from archived machine-readable results."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = Path('article-figures')
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.labelsize':9,'savefig.dpi':300,'pdf.fonttype':42,
                     'axes.titleweight':'bold','svg.fonttype':'none'})
COL = ['#34475F','#138481','#AD591B']
GROUPS = ['Mass only','Friction only','Combined']

def read(key): return json.loads(next((HERE/'results').glob(f'{key}-*.json')).read_text())
def save(fig, name, headers, rows):
    for fmt in ('png','svg','pdf'):
        fig.savefig(OUT/f'{name}.{fmt}',bbox_inches='tight',facecolor='white')
    with (OUT/f'{name}.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(headers);writer.writerows(rows)
    plt.close(fig)
def panel(ax,ylabel):
    ax.set_ylabel(ylabel);ax.grid(axis='y',color='#dce4ef',linewidth=.65);ax.set_axisbelow(True)

def r16():
    data=read('R16')
    fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    rows=[]; base=np.array(data['classic']['screen_per_case'])
    for j,key in enumerate(('11','22')):
        m=data['models'][key]
        assert m['RL_completion']==m['imitation_completion']==data['classic']['completion']==24
        z=np.array([base,m['screen_per_case_imitation'],m['screen_per_case_RL']])
        for r in range(24): rows.append([key,'BCD'[r//8],r%8+1,*z[:,r]])
        for i,col in enumerate(COL):
            ax[0].bar(j+(i-1)*.23,z[i].mean(),.21,color=col,label=['Computed torque','Imitation only','Policy search (RL)'][i] if j==0 else None)
        delta=(1-z[2].reshape(3,8).mean(1)/base.reshape(3,8).mean(1))*100
        assert np.allclose(delta,[m['strata_improvement_pct'][x] for x in 'BCD'])
        ax[1].bar(np.arange(3)+(j-.5)*.32,delta,.29,color=[COL[1],COL[2]][j],label=f'Policy seed {key}')
    ax[0].set_xticks([0,1],['Seed 11','Seed 22']);ax[0].legend(frameon=False,fontsize=8)
    ax[0].set_ylim(0,1.52);ax[0].set_title('A  Tracking accuracy by policy seed',loc='left')
    panel(ax[0],'Mean joint RMSE (deg)')
    ax[1].axhline(0,color=COL[0],linewidth=1);ax[1].set_xticks(range(3),GROUPS)
    ax[1].set_ylim(-75,112);ax[1].legend(frameon=False,fontsize=8,loc='upper center',ncols=2)
    ax[1].set_title('B  Benefit varies by uncertainty type',loc='left');panel(ax[1],'RMSE reduction vs computed torque (%)')
    fig.suptitle('R16   Direct-torque policy search | Exploratory, 24 matched clean episodes per policy')
    save(fig,'R16_policy_search',['policy_seed','stratum','case_in_stratum','classic_rmse_deg','imitation_rmse_deg','rl_rmse_deg'],rows)

def r14():
    data=read('R14'); rows=[]
    fig,ax=plt.subplots(figsize=(7.1,4.15),layout='constrained')
    for j,noise in enumerate(('clean','mild','stress')):
        vals=[]
        for i,g in enumerate(('Bmass','Cfriction','Dcombined')):
            a=data[noise][f'all-{g}']
            vals.append(a['pct_reduction'])
            rows.append([noise,g,a['pairs'],a['physical_cases'],a['nominal_rmse'],a['adaptive_rmse'],a['pct_reduction']])
        ax.bar(np.arange(3)+(j-1)*.24,vals,.21,label=noise.capitalize(),color=COL[j])
    ax.axhline(0,color=COL[0],linewidth=1)
    ax.set_xticks(range(3),GROUPS);ax.legend(loc='lower left',frameon=False,ncols=3)
    ax.set_ylim(-58,105);panel(ax,'RMSE reduction vs computed torque (%)')
    ax.set_title('R14   Adaptive computed torque under sensor noise (not RL)',loc='left')
    save(fig,'R14_adaptive_noise',['noise','stratum','pairs','physical_cases','classic_rmse_deg','adaptive_rmse_deg','reduction_pct'],rows)
def r15():
    data=read('R15'); rows=[]
    fig,ax=plt.subplots(figsize=(6.9,3.8),layout='constrained')
    for j,item in enumerate(data):
        for i,m in enumerate(('classical','imitation','refined_RL')):
            v=item[m];rows.append([item['seed'],m,v['n'],v['completed'],v['joint_RMSE']])
            ax.bar(j+(i-1)*.24,v['joint_RMSE'],.22,color=COL[i],label=['Computed torque','Imitation only','Anchored DDPG'][i] if j==0 else None)
    ax.set_ylim(0,1.85);ax.legend(frameon=False,ncols=3,loc='upper left',fontsize=8);ax.set_xticks(range(2),['Seed 11','Seed 22'])
    panel(ax,'Mean joint RMSE (deg)');ax.set_title('R15   Online DDPG did not preserve the imitation gain',loc='left')
    save(fig,'R15_ddpg_ablation',['policy_seed','method','attempted','completed','rmse_deg'],rows)
def early(run):
    records=[]
    if run==12:
        for k,r in read('R12').items():
            if k.startswith('archived'):continue
            method,seed=k.split('-') if '-' in k else (k,'')
            records.append([seed,method,r['attempts'],r['completed'],r['mean_complete']])
    else:
        for r in read('R13')['aggregate']:
            records.append([r['model_seed'] or '',r['method'],r['attempted'],r['completed'],r['joint_score_deg']])
    labels=[f"{t[1].replace('_',' ').capitalize()}"+(f' · {t[0]}' if t[0] else '') for t in records]
    fig,ax=plt.subplots(1,2,figsize=(9,4.95),layout='constrained',gridspec_kw={'width_ratios':[1.15,1]})
    for j,(s,m,n,c,v) in enumerate(records):
        color=COL[0] if not s else (COL[1] if c==n else COL[2])
        if v is not None: ax[0].scatter(v,j,color=color,s=32,zorder=3)
        else: ax[0].text(.025,j,'No completed episodes',transform=ax[0].get_yaxis_transform(),va='center',fontsize=7,color=COL[2])
        ax[1].barh(j,100*c/n,color=color,height=.5)
        ax[1].text(103,j,f'{c}/{n}',va='center',fontsize=8)
    ax[0].set_xscale('log');ax[0].set_xlabel('RMSE of completed episodes (deg; log scale)')
    ax[1].set_xlabel('Completion rate (%)');ax[1].set_xlim(0,126);ax[1].set_xticks([0,25,50,75,100])
    for a in ax:
        a.set_ylim(len(labels)-.5,-.5);a.grid(axis='x',alpha=.25);a.set_axisbelow(True)
    ax[0].set_yticks(range(len(labels)),labels);ax[1].set_yticks([])
    title={12:'Reward design ablation',13:'Imitation and warm-start DDPG ablation'}[run]
    fig.suptitle(f'R{run}   {title} | Exploratory')
    save(fig,f'R{run}_completion_and_error',['seed','method','attempted','completed','complete_only_rmse_deg'],records)
if __name__=='__main__':
    early(12);early(13);r14();r15();r16()
