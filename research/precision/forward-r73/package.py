import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
P=Path(__file__).resolve().parent;N=P.parent;D=P/'run'
def pack(name,files):
 out=P/name
 with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=5) as z:
  for f in sorted(set(files)):z.write(f,str(f.relative_to(N)))
 with ZipFile(out) as z:assert z.testzip() is None
 print(out,hashlib.sha256(out.read_bytes()).hexdigest(),out.stat().st_size,flush=True)
L=json.loads((D/'lock.json').read_text())
assert all(hashlib.sha256((N/f).read_bytes()).hexdigest()==v for f,v in L['sha'].items())
files=[N/f for f in L['sha']]+[P/f for f in ('launch.sh','package.py','REPLAY.md','versions.txt','preflight.log')]+[D/f for f in ('lock.json','preflight.json')]+[N/'r65/run/fits.json']
stage=sys.argv[1]
if stage=='frozen':
 assert not (P/'R73-frozen.zip').exists()
 pack('R73-frozen.zip',files)
elif stage=='contract':
 assert not (P/'R73-threshold-contract.zip').exists()
 pack('R73-threshold-contract.zip',files+[P/'calibration.log',D/'threshold-contract.json',D/'cal-features.json',D/'cal-raw.jsonl.gz'])
elif stage=='final':
 pack('R73-results.zip',files+[P/f for f in ('audit.py','eligibility.py','report.py','audit.log','calibration.log','rollout.log')]+[D/f for f in ('scores.json','cal-features.json','test-features.json','threshold-contract.json')]+[f for f in P.glob('R73-*') if f.suffix not in ('.zip',)])
 if not (P/'R73-test-raw.zip').exists():pack('R73-test-raw.zip',[D/'test-raw.jsonl.gz'])
else:raise ValueError(stage)
