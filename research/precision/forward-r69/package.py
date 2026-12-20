from pathlib import Path
import hashlib,json,sys,zipfile
P=Path(__file__).resolve().parent;B=P.parent;D=P/'run'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
L=json.loads((D/'lock.json').read_text())
assert all(sha(B/k)==v for k,v in L['sha'].items())
files=[B/k for k in L['sha']]+[D/'lock.json',B/'r65/run/fits.json']+[P/k for k in ('package.py','launch.sh','REPLAY.md')]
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
if phase=='frozen':pack('R69-frozen.zip',files)
if phase=='final':
 raw=[pack(f'R69-raw-{t}.zip',[D/f'{t}.jsonl.gz']) for t in ('rest','moving')]
 p=P/'R69-raw-parts.json';p.write_text(json.dumps(raw,indent=2))
 pack('R69-evidence.zip',files+[p,P/'report.py',P/'audit.py',P/'rollout.log',P/'audit.log']+[f for f in P.glob('R69-*') if f.suffix not in ('.zip',)]+[f for f in D.glob('*.json')])
