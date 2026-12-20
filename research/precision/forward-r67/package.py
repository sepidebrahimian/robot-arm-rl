from pathlib import Path
import hashlib,json,sys,zipfile
P=Path(__file__).resolve().parent;B=P.parent;D=P/'run'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
L=json.loads((D/'lock.json').read_text())
assert all(sha(B/k)==v for k,v in L['sha'].items())
files=[B/k for k in L['sha']]+[D/'lock.json',D/'preflight.json',B/'r65/run/fits.json']+[P/k for k in ('audit.py','package.py','launch.sh','REPLAY.md')]
def pack(name,fs):
 p=P/name
 fs=sorted(set(fs)); manifest=''.join(f'{sha(f)}  {f.relative_to(B)}\n' for f in fs)
 with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
  for f in fs:z.write(f,f.relative_to(B),compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else None)
  z.writestr('MANIFEST.sha256',manifest)
 with zipfile.ZipFile(p) as z:assert z.testzip() is None
 d=dict(name=name,sha256=sha(p),bytes=p.stat().st_size,files=len(fs)+1)
 print(json.dumps(d),flush=True);return d
phase=sys.argv[1]
if phase=='frozen':pack('R67-frozen.zip',files)
if phase=='selection':pack('R67-selection.zip',[D/k for k in ('val-fits.json','validation.json','selection.json','lock.json')])
if phase=='erratum':pack('R67-erratum.zip',[P/k for k in ('numeric_replay.py','ERRATUM.md','R67-restart.json','numeric.log','holdout.log')])
if phase=='final':
 raw=[pack(f'R67-raw-{t}.zip',[D/f'{t}.jsonl.gz']) for t in ('rest','moving')]
 p=P/'R67-raw-parts.json';p.write_text(json.dumps(raw,indent=2))
 pack('R67-evidence.zip',files+[p,*[P/k for k in ('report.py','rollout.log','audit.log','numeric_replay.py','ERRATUM.md','R67-restart.json','corrected-holdout.log','selection.log','fixed-crosscheck.log','compare_fixed.py','numeric.log')]]+[f for f in P.glob('R67-*') if f.suffix not in ('.zip',)]+[f for f in D.glob('*.json') if not f.name.startswith('original-')])
