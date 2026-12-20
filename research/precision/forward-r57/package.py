import gzip, hashlib, json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
P=Path(__file__).resolve().parent
N=P.parent; D=P/'run'
def pack(name,files):
 out=P/name
 with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=5) as z:
  for f in sorted(set(files)):z.write(f,str(f.relative_to(N)))
 with ZipFile(out) as z:assert z.testzip() is None
 print(out,hashlib.sha256(out.read_bytes()).hexdigest(),out.stat().st_size,flush=True)
if (P/'R57-summary.json').exists() and not (P/'R57-unload-examples.png').exists():
 import subprocess,sys
 subprocess.run([sys.executable,str(P/'examples.py')],check=True)
L=json.loads((D/'lock.json').read_text())
assert all(hashlib.sha256((N/f).read_bytes()).hexdigest()==v for f,v in L['sha'].items())
files=[N/f for f in L['sha']]+[P/f for f in ('launch.sh','audit.py','replay_verify.py','report.py','examples.py','package.py','REPLAY.md')]+[D/f for f in ('lock.json','preflight.json')]+[N/'r56/run/fits.json',N/'r55/versions.txt']
if not (P/'R57-frozen.zip').exists():pack('R57-frozen.zip',files)
if (P/'R57-summary.json').exists():
 pack('R57-results.zip',files+[f for f in P.glob('R57-*') if f.suffix not in ('.zip',)]+[P/'rollout.log',P/'audit.log',D/'fits.json',D/'scores.json']+([P/'replay.log'] if (P/'replay.log').exists() and 'REPLAYED' in (P/'replay.log').read_text() else []))
 if all((P/f'R57-raw-{i}.zip').exists() for i in range(1,5)):raise SystemExit(0)
 with gzip.open(D/'traces.jsonl.gz','rb') as src:
  lines=0
  for i in range(1,5):
   f=D/f'traces-part{i}.jsonl.gz'
   with gzip.open(f,'wb',compresslevel=6) as dst:
    for _ in range(204):
     line=src.readline(); assert line
     dst.write(line);lines+=1
   pack(f'R57-raw-{i}.zip',[f])
  assert lines==816 and not src.readline()
