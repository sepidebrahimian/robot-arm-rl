from pathlib import Path
import hashlib,zipfile
p=Path(__file__).resolve().parent.parent;d=p/'r50'
names=[d/x for x in ['r50.py','audit.py','package.py','PROTOCOL.md','REPLAY.md','rollout.log','audit.log','R50-گزارش.md','R50-comparison.csv','R50-paired.csv','R50-switch-velocity.csv','R50-recovery.csv','R50-tip-only.png','R50-tip-only.svg','R50-tip-only.pdf']]
names+=sorted((d/'run').glob('*'))
names+=[p/'r49/r49.py',*[p/'r44a-restored'/x for x in ['active.py','r44.py','identifier_source.py']]]
names+=[p/'r42/pinned/configs/study.json',*sorted((p/'r42/pinned/src/robot_arm_rl').glob('*.py'))]
out=d/'R50-evidence.zip'
assert all(f.is_file() for f in names)
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for f in names:z.write(f,str(f.relative_to(p)))
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None
 assert len(z.namelist())>=40 and 'r50/R50-گزارش.md' in z.namelist() and 'r50/run/traces.jsonl.gz' in z.namelist()
print(hashlib.sha256(out.read_bytes()).hexdigest(),out.stat().st_size,len(names))
