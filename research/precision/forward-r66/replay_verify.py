"""Fresh deterministic check of both endpoint and learned paths including true viscosity jumps."""
from pathlib import Path
import gzip,json
from stable_baselines3 import DDPG
import r49,r56,r66
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json'); rows=L['splits']['test']; ex=r56.policy(r66.ID,L)
fixed=min(js(D/'fixed-val.json'),key=lambda a:(a['objective'],a['alpha']))['alpha']
m={'dob':r66.const(0.),'frozen':r66.const(1.),'fixed':r66.const(fixed)}
for s in L['seeds']:
 q=D/str(s);a=js(q/'selected.json'); f=q/f"{a['steps']}.zip";assert r49.sha(f)==a['sha']
 m[str(s)]=(lambda model:lambda o,e:model.predict(o,deterministic=True)[0])(DDPG.load(f,device='cpu'))
cases=[next(x for x in rows if x['tier']==t and x['plant']==p and x['noise']=='stress') for t,p in (('rest','viscDown'),('moving','bothUp'))]
index={a['id']:a for a in cases};fits=js(D/'test-fits.json');n=dec=0
for ln in gzip.open(D/'traces.jsonl.gz','rt'):
 j=json.loads(ln)
 if j['id'] not in index:continue
 c=index[j['id']];e=r66.Task([c],fits,ex,capture=True);pi=m[j['arm']];r66.result(e,c,pi)
 assert e.trace==j['tr'] and e.ev==j['ev'] and e.x.tolist()==j['x']
 n+=1;dec+=len(e.trace)
assert n==16
print('REPLAYED',n,'fresh episodes exact',dec,'native decisions')
