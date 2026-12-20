from pathlib import Path
import hashlib,zipfile
p=Path(__file__).resolve().parent.parent;d=p/'r49'
names=[d/x for x in ['r49.py','audit.py','package.py','PROTOCOL.md','REPLAY.md','rollout.log','audit.log','R49-گزارش.md','R49-comparison.csv','R49-paired.csv','R49-switch-velocity.csv','R49-recovery.csv','R49-load-step.png','R49-load-step.svg','R49-load-step.pdf']]
names+=sorted((d/'run').glob('*'))
names+=[p/'r44a-restored'/x for x in ['active.py','r44.py','identifier_source.py']]
names+=[p/'r42/pinned/configs/study.json',*sorted((p/'r42/pinned/src/robot_arm_rl').glob('*.py'))]
out=d/'R49-evidence.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for f in names:z.write(f,str(f.relative_to(p)))
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print(hashlib.sha256(out.read_bytes()).hexdigest(),out.stat().st_size)
