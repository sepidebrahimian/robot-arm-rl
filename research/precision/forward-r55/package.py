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
 print(out,hashlib.sha256(out.read_bytes()).hexdigest(),out.stat().st_size)
L=json.loads((D/'lock.json').read_text())
assert all(hashlib.sha256((N/f).read_bytes()).hexdigest()==v for f,v in L['sha'].items())
files=[N/f for f in L['sha']]+[P/f for f in ('launch.sh','audit.py','report.py','diagnostics.py','package.py','REPLAY.md','versions.txt','prepare.log')]+[D/f for f in ('lock.json','train-fits.json','val-fits.json','test-fits.json')]
if not (P/'R55-frozen.zip').exists():pack('R55-frozen.zip',files)
if (P/'R55-summary.json').exists():
 pack('R55-results.zip',files+[f for f in P.glob('R55-*') if f.suffix not in ('.zip',)]+[P/'test.log',P/'audit.log',D/'integral-val.json',D/'test.json']+list((P/'logs').glob('*.log')))
 pack('R55-raw.zip',[D/'test-traces.jsonl.gz'])
 pack('R55-checkpoints.zip',[f for seed in L['seeds'] for f in (D/str(seed)).glob('*')])
