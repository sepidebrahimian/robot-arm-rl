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
files=[N/f for f in L['sha']]+[P/f for f in ('launch.sh','package.py','REPLAY.md','versions.txt','prepare.log')]+[D/f for f in ('lock.json','preflight.json','fits.json')]+[N/'r71/run/test-fits.json']
if not (P/'R72-frozen.zip').exists():pack('R72-frozen.zip',files)
if (P/'R72-summary.json').exists():
 ck=[]
 pack('R72-results.zip',files+ck+[f for f in P.glob('R72-*') if f.suffix not in ('.zip',)]+[P/'report.py',P/'audit.py',P/'replay_verify.py',P/'rollout.log',P/'audit.log',P/'replay.log',D/'scores.json'])
 if all((P/f'R72-raw-{i}.zip').exists() for i in range(1,9)):raise SystemExit(0)
 with gzip.open(D/'traces.jsonl.gz','rb') as src:
  lines=0
  for i in range(1,9):
   f=D/f'traces-part{i}.jsonl.gz'
   with gzip.open(f,'wb',compresslevel=6) as dst:
    for _ in range(154):
     line=src.readline(); assert line
     dst.write(line);lines+=1
   pack(f'R72-raw-{i}.zip',[f])
  assert lines==1232 and not src.readline()
