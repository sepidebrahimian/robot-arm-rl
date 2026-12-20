"""Fresh deterministic check of all fixed and learned paths including viscosity jumps."""
from pathlib import Path
import gzip,json
from stable_baselines3 import DDPG
import r49,r56,r58,r67,r68,r70
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json'); rows=L['splits']['test']; ex=r56.policy(r70.ID,L)
base={n:r67.const((a,a)) for n,a in [('dob',0.),('frozen',1.),('scalar',r68.INIT)]};base['predictive']=lambda o,e:e.select()
m={}
for s in L['seeds']:
 q=D/str(s);a=js(q/'selected.json'); f=q/f"{a['steps']}.zip";assert r49.sha(f)==a['sha']
 m[str(s)]=(lambda model:lambda o,e:model.predict(o,deterministic=True)[0])(DDPG.load(f,device='cpu'))
cases=[next(x for x in rows if x['tier']==t and x['plant']==p and x['noise']=='stress') for t,p in (('rest','viscDown'),('moving','bothUp'))]
index={a['id']:a for a in cases};fits=js(D/'test-fits.json');n=dec=0
for ln in gzip.open(D/'traces.jsonl.gz','rt'):
 j=json.loads(ln)
 if j['id'] not in index:continue
 c=index[j['id']]
 if j['arm'] in base:
  e=r68.Task([c],fits,ex,capture=True);pi=base[j['arm']]
  rf=r58.ref_of(c['route']); reps=[rf.at(j*.02) for j in range(201+r68.H)]; e.preview=[reps[j:j+r68.H+1] for j in range(201)]
 else:e=r70.Task([c],fits,None,capture=True);pi=m[j['arm']]
 r70.metrics(e,c,pi)
 assert e.trace==j['tr'] and e.ev==j['ev'] and e.x.tolist()==j['x']
 n+=1;dec+=len(e.trace)
assert n==18
print('REPLAYED',n,'fresh episodes exact',dec,'native decisions')
