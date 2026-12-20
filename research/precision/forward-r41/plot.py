import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
rows=json.loads((P/'pairs.json').read_text())
d=[x for x in rows if x['base']=='ct']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,2,figsize=(10.5,4.4),dpi=185)
for h,color,label in [(False,'#94a3b8','Other matched cases'),(True,'#1d4ed8','Primary B–D')]:
 z=[q for q in d if (q['path']=='primary' and q['case'] in 'BCD')==h]
 axs[0].scatter([q['delta']['rmse'] for q in z],[q['delta']['return_native'] for q in z],s=11,alpha=.52,color=color,label=label)
axs[0].axhline(0,color='#334155',linewidth=.75);axs[0].axvline(0,color='#334155',linewidth=.75)
axs[0].set_xlabel('DDPG minus classical joint RMSE (deg)');axs[0].set_ylabel('DDPG minus classical native return');axs[0].legend(frameon=False,fontsize=8)
labels=['RMSE','Native return','Discounted return'];counts=[7,20,20]
for j,n in enumerate(counts):
 axs[1].barh(j,720-n,color='#1d4ed8',height=.58,label='Classical preferred' if j==0 else '')
 axs[1].barh(j,n,left=720-n,color='#b45309',height=.58,label='DDPG preferred' if j==0 else '')
 axs[1].text(350,j,f'{720-n}',ha='center',va='center',color='white',fontweight='bold')
 axs[1].text(728,j,f'{n}',ha='left',va='center',color='#92400e',fontweight='bold')
axs[1].set_yticks(range(3),labels);axs[1].set_xlim(0,760);axs[1].invert_yaxis();axs[1].set_xlabel('Matched comparisons (720 per metric)')
axs[1].legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.35),fontsize=8,ncol=2)
fig.suptitle('R41 · The native reward also preferred classical control on the frozen study',fontweight='bold')
fig.text(.5,.025,'Retrospective audit; repeated scenarios share the same classical trace across seeds.',ha='center',color='#475569')
fig.subplots_adjust(left=.085,right=.97,bottom=.24,top=.81,wspace=.50)
fig.savefig(P/'R41-reward.png');fig.savefig(P/'R41-reward.svg')
