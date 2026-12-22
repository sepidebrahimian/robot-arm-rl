from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import sys
import run_r84 as R
P=Path(__file__).resolve().parent
assert sha256((P/'R84-protocol-frozen.zip').read_bytes()).hexdigest()=='e8248a5b189c0e275c1278023f8b6f91ea53a28026e138861b95f8a8dde78210'
assert sha256((P/'run/frozen.json').read_bytes()).hexdigest()=='646a2a406898d4341d47b1b421bd731cb14c062c2684c2ebe79923d25589d002'
a=P/'R84-qa-metadata-only.zip'
assert sha256(a.read_bytes()).hexdigest()=='2118147149a2db92b3126ca9baacb354470708d13a9fef7d3f97708a25df3d35'
with ZipFile(a) as z:
    assert z.testzip() is None
    for s in ('qa_posture84.py','R84-QA-REPLAY-only.md'):assert z.read(s)==(P/s).read_bytes()
import qa_posture84 as Q
import finalize84 as FF
print('R84_INTEGRITY_EDGE exact freeze and QA-only metadata adapter verified',flush=True)
saved=R.read_all
R.read_all=Q.with_posture_alias
try:
    if sys.argv[1:] == ['qualify']:
        Q.qualify_with_metadata_only()
    else:
        F=R.fixture_lock()
        O=R.load(R.D/'fixture-metadata-overlay.json')
        assert O['source_freeze']==F['freeze_sha'] and O['qualification_original_control_and_assertions_unchanged']
        if sys.argv[1:] == ['finalize']:FF.main()
        else:R.main()
finally:
    R.read_all=saved
