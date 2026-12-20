"""Fresh deterministic check of all fixed, direct/projected and newly learned paths."""
from pathlib import Path
import gzip,json
import r49,r56,r70,r71,r72
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json'); rows=L['cases']
r71.GF=js(D/'fits.json');r71.GEX=r56.policy(r71.ID,L)
r71.GDIR={s:r71.load_model(P.parent/info['file']) for s,info in L['prior'].items()}
r71.GM={}
cases=[next(x for x in rows if x['tier']==t and x['plant']==p and x['noise']=='stress') for g,t,p in (('focus','rest','viscDown'),('primary','moving','bothUp'))]
index={a['id']:a for a in cases};refer={}
for ln in gzip.open(D/'traces.jsonl.gz','rt'):
 j=json.loads(ln)
 if j['id'] in index:refer[j['id'],j['arm']]=j
n=dec=0
for c in cases:
 scores,lines=r71.trial(c)
 for l in lines:
  j=json.loads(l)
  assert j==refer[j['id'],j['arm']]
  n+=1;dec+=len(j['tr'])
assert n==28
print('REPLAYED',n,'fresh episodes exact',dec,'native decisions')
