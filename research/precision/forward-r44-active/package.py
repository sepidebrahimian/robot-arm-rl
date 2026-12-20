from pathlib import Path
import hashlib,zipfile
p=Path(__file__).resolve().parent
names=['active.py','audit.py','package.py','r44.py','identifier_source.py','PROTOCOL.md','REPLAY.md','primary.log','audit.log','summary.json','R44A-گزارش.md','comparison.csv','R44-original-m1-audit.csv','R44A-active-bound.png','R44A-active-bound.pdf','R44A-active-bound.svg','primary/lock.json','primary/preflight.json','primary/rows.json','primary/traces.jsonl.gz','repo/configs/study.json']
names += [str(x.relative_to(p)) for x in sorted((p/'repo/src/robot_arm_rl').glob('*.py'))]
out=p/'R44A-evidence.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for n in names:z.write(p/n,n)
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print(hashlib.sha256(out.read_bytes()).hexdigest(),out.stat().st_size)
