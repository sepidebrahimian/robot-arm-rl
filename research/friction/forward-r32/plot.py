from r32 import H,NAMES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
def main():
 e=pd.read_csv(H/'estimator-summary.csv'); c=pd.read_csv(H/'exploratory-prediction.csv')
 f,ax=plt.subplots(2,4,figsize=(14,6),layout='constrained',sharex=True)
 for i,route in enumerate(('periodic','harmonic')):
  for j,p in enumerate(NAMES):
   a=ax[i,j]
   for n,color in zip(('clean','mild','stress'),('#20639B','#009C8D','#C94A2E')):
    s=e[(e.route==route)&(e.group=='C')&(e.param==p)&(e.noise==n)].set_index('phase').loc[['warm','mid','late']]
    a.plot(range(3),s.mae,'o-',color=color,label=n)
   a.set_xticks(range(3),['0–0.5','0.5–2','2–4'])
   a.grid(alpha=.22); a.set_title(f'{route} · {p}'); a.set_ylabel('MAE (kg)' if j<2 else 'MAE (N m s/rad)')
 ax[0,-1].legend(frameon=False)
 f.suptitle('R32 | C: estimator error when only friction differs',fontsize=17,fontweight='bold')
 for ext in ('png','svg','pdf'):f.savefig(H/f'R32-C-estimator.{ext}',dpi=180)
 plt.close(f)
 s=pd.read_csv(H/'sensitivity.csv'); z=s[(s.group=='C')&(s.phase=='late')]
 f,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for i,route in enumerate(('periodic','harmonic')):
  a=ax[i]
  for j,n in enumerate(('clean','mild','stress')):
   d=z[(z.route==route)&(z.source=='measured')&(z.noise==n)].set_index('param').loc[list(NAMES)]
   a.bar([k+.22*(j-1) for k in range(4)],d.scaled_norm,width=.20,label=n)
  a.set_xticks(range(4),list(NAMES));a.set_yscale('log');a.grid(axis='y',alpha=.2);a.set_title(route);a.set_ylabel('Scaled column norm per √window')
 ax[1].legend(frameon=False)
 f.suptitle('R32 | C: excitation strength by parameter (late epoch)',fontsize=16,fontweight='bold')
 for ext in ('png','svg','pdf'):f.savefig(H/f'R32-C-sensitivity.{ext}',dpi=180)
 plt.close(f)
if __name__=='__main__':main()
