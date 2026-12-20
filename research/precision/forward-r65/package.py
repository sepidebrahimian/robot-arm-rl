from pathlib import Path
import hashlib,json,sys,zipfile
P=Path(__file__).resolve().parent;B=P.parent
D=P/'run'
d=json.loads((D/'lock.json').read_text())
files=[*(P/k for k in ['PROTOCOL.md','REPLAY.md','r65.py','audit.py','report.py','analyze.py','package.py','rollout.log','audit.log',
                       'R65-by-tier.csv','R65-cases.csv','R65-summary.json','R65-observer.png','R65-observer.svg','R65-observer.pdf','R65-گزارش.md']),
       *(q for q in sorted(D.glob('*')) if not q.name.startswith('traces-')),
       *(B/k for k in d['sha'] if B/k not in (P/'r65.py',P/'PROTOCOL.md')),
       B/'r54/audit.py']
raw=sorted(D.glob('traces-*.jsonl.gz'));assert len(raw)==2
def zipit(p,paths):
 manifest=''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(B)}\n' for f in paths)
 with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
  for f in paths:
   z.write(f,f.relative_to(B),compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else None)
  z.writestr('MANIFEST.sha256',manifest)
 with zipfile.ZipFile(p) as z:assert z.testzip() is None
 return dict(name=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),size=p.stat().st_size,files=len(paths)+1)
result=[]
for f in raw:
 q=P/('R65-raw-'+f.name.replace('traces-','').replace('.jsonl.gz','.zip'))
 if q.exists():
  with zipfile.ZipFile(q) as z:
   assert z.testzip() is None
   member=str(f.relative_to(B))
   assert hashlib.sha256(z.read(member)).digest()==hashlib.sha256(f.read_bytes()).digest()
  result.append(dict(name=q.name,sha256=hashlib.sha256(q.read_bytes()).hexdigest(),size=q.stat().st_size,files=2))
 else:result.append(zipit(q,[f]))
meta=P/'R65-raw-parts.json';meta.write_text(json.dumps(result,indent=2)+'\n');files.append(meta)
if '--raw-only' in sys.argv:
 print(json.dumps(result,indent=2));sys.exit(0)
p=P/'R65-evidence.zip'
result.insert(0,zipit(p,list(dict.fromkeys(files))))
print(json.dumps(result,indent=2))

