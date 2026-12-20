"""Replay R16 frozen checkpoints; export every trajectory and predetermined representatives."""
import csv,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'guarded'))
from r17 import evaluate,model,read_scenarios

torch.set_num_threads(1)
root=Path('runs/guarded-r16');out=Path('article-figures')
record=json.loads((root/'result.json').read_text())
cases=read_scenarios(root/'screen.csv')
all_records={}
for label in ('classic','imitation-11','rl-11','imitation-22','rl-22'):
    if label=='classic': m=v=None;expected=record['classic']['screen_per_case']
    else:
        arm,seed=label.split('-');m,h=model(int(seed));item=record['models'][seed]
        assert h==item['init_sha256']
        v=np.asarray(item['selected']['v']) if arm=='rl' else np.zeros(6)
        expected=item['screen_per_case_RL' if arm=='rl' else 'screen_per_case_imitation']
    p=out/f'R16_trace_{label}.csv'
    with p.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('case start time_s ref1_deg ref2_deg q1_deg q2_deg error1_deg error2_deg torque1_nm torque2_nm terminated truncated'.split())
        rows=evaluate(m,cases,v,sink=w)
    assert all(x['complete'] for x in rows)
    np.testing.assert_allclose([r['joint_score_deg'] for r in rows],expected,atol=2e-6,rtol=0.)
    with p.open() as f: all_records[label]=list(csv.DictReader(f))

plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(4,3,figsize=(11,8),sharex=True,layout='constrained')
short={}
base=np.array(record['classic']['screen_per_case'])
for j,g in enumerate('BCD'):
    q=base[j*8:(j+1)*8]
    case=cases[j*8+np.argsort(q,kind='stable')[3]]
    short[g]=[case.case_id,case.start_id]
    for label,col in [('classic','#34475F'),('rl-11','#138481'),('rl-22','#AD591B')]:
        rr=[r for r in all_records[label] if r['case']==case.case_id and int(r['start'])==case.start_id]
        assert len(rr)==200
        t=np.array([float(r['time_s']) for r in rr])
        for i,k in enumerate(('error1_deg','error2_deg','torque1_nm','torque2_nm')):
            a=axs[i,j];a.plot(t,[float(r[k]) for r in rr],color=col,label=label.replace('classic','Computed torque').replace('rl-','RL seed '),lw=1.3)
            a.axhline(0,color='#bdcbd8',lw=.5)
            if j==0:a.set_ylabel(('Joint 1 error (deg)','Joint 2 error (deg)','Joint 1 torque (N m)','Joint 2 torque (N m)')[i])
            if i==3:a.set_xlabel('Time (s)')
    axs[0,j].set_title(['B   Mass only','C   Friction only','D   Combined'][j])
for row in axs:
    lo=min(a.get_ylim()[0] for a in row);hi=max(a.get_ylim()[1] for a in row)
    for a in row:a.set_ylim(lo,hi)
axs[0,0].legend(frameon=False,fontsize=7)
fig.suptitle('R16   Joint tracking error and applied torque | Fixed lower-median classical RMSE case per stratum')
for fmt in ('png','svg','pdf'):fig.savefig(out/f'R16_error_torque_traces.{fmt}',dpi=300,bbox_inches='tight')
(out/'R16_trace_selection.json').write_text(json.dumps(short,indent=2)+'\n')
print('R16 reproduced results and 24,000 time points across 120 rollouts',short)
