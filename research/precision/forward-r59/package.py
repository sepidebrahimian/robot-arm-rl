from pathlib import Path
import hashlib,zipfile
P=Path(__file__).resolve().parent;B=P.parent
files=[*(P/k for k in ['PROTOCOL.md','REPLAY.md','r59.py','audit.py','report.py','package.py','rollout.log','audit.log',
                       'R59-figure-data.csv','R59-prediction.png','R59-prediction.svg','R59-prediction.pdf','R59-گزارش.md']),
       *sorted((P/'run').glob('*')),
       *(B/k for k in ['r58/r58.py','r57/r57.py','r56/r56.py','r55/r55.py','r54/r54.py','r54/audit.py','r50/r50.py',
                         'r49/r49.py','r44a-restored/active.py','r44a-restored/r44.py','r44a-restored/identifier_source.py','r42/pinned/configs/study.json']),
       *sorted((B/'r42/pinned/src/robot_arm_rl').glob('*.py'))]
manifest=''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(B)}\n' for f in files)
p=P/'R59-evidence.zip'
with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.relative_to(B))
 z.writestr('MANIFEST.sha256',manifest)
with zipfile.ZipFile(p) as z:assert z.testzip() is None
print('SHA256',hashlib.sha256(p.read_bytes()).hexdigest(),'size',p.stat().st_size,'files',len(files)+1)

