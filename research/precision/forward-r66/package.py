import gzip, hashlib, json,sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
P=Path(__file__).resolve().parent
N=P.parent; D=P/'run'
def pack(name,files,metadata=None):
 out=P/name
 with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=5) as z:
  for f in sorted(set(files)):z.write(f,str(f.relative_to(N)))
  for k,v in (metadata or {}).items():z.writestr(k,json.dumps(v,indent=2))
 with ZipFile(out) as z:assert z.testzip() is None
 print(out,hashlib.sha256(out.read_bytes()).hexdigest(),out.stat().st_size,flush=True)
L=json.loads((D/'lock.json').read_text())
assert all(hashlib.sha256((N/f).read_bytes()).hexdigest()==v for f,v in L['sha'].items())
files=[N/f for f in L['sha']]+[P/f for f in ('launch.sh','audit.py','replay_verify.py','package.py','REPLAY.md','versions.txt','prepare.log')]+[D/f for f in ('lock.json','preflight.json','train-fits.json','val-fits.json','test-fits.json')]+[N/'r65/run/fits.json',N/'r60/run/lock.json']
if len(sys.argv)>1:
 k=int(sys.argv[1]);assert k in L['budgets']
 if not (P/f'R66-{k}-snapshots.zip').exists():
  out=[];meta={}
  for s in L['seeds']:
   d=D/str(s); val=json.loads((d/'validation.json').read_text())
   data=next(m for m in val if m['steps']==k);f=d/f'{k}.zip';assert hashlib.sha256(f.read_bytes()).hexdigest()==data['sha']
   out.append(f);meta[f'r66/run/{s}/validation-at-{k}.json']=data
  pack(f'R66-{k}-snapshots.zip',out,meta)
 exit()
if not (P/'R66-frozen.zip').exists():pack('R66-frozen.zip',files)
if (P/'R66-summary.json').exists():
 ck=[f for seed in L['seeds'] for f in (D/str(seed)).glob('*')]
 pack('R66-results.zip',files+ck+[f for f in P.glob('R66-*') if f.suffix not in ('.zip',)]+[P/'report.py',P/'test.log',P/'audit.log',P/'replay.log',D/'fixed-val.json',D/'scores.json']+list((P/'logs').glob('*.log')))
 if all((P/f'R66-raw-{i}.zip').exists() for i in range(1,5)):raise SystemExit(0)
 with gzip.open(D/'traces.jsonl.gz','rb') as src:
  lines=0
  for i in range(1,5):
   f=D/f'traces-part{i}.jsonl.gz'
   with gzip.open(f,'wb',compresslevel=6) as dst:
    for _ in range(128):
     line=src.readline(); assert line
     dst.write(line);lines+=1
   pack(f'R66-raw-{i}.zip',[f])
  assert lines==512 and not src.readline()
