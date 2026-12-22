"""Integrity edge: exact original R82 freeze plus independently archived import-only overlay."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from runpy import run_path
import json,sys

P=Path(__file__).resolve().parent
A={'R82-protocol-frozen.zip':'9f9be8d400979fa375658cc7f0856e64e38c4a82619fa9ed53a8b12e075f833a',
   'R82-import-compatibility.zip':'38992b67885e9a14438bd8cd56e112c343302afa1d753c97f4077d0c18e11b32',
   'R82-fixture-hook-restoration.zip':'82f02abd6f99995b78b2018d7fe5bf952f8916dbdcf2c58f4472e95a8af9260e',
   'R82-qa-origin-normalization.zip':'82ffb2ecac0111057bcb52286ce0a1581d3045bbd78ddc34af8ff8ab19c937a6'}
for f,h in A.items():assert sha256((P/f).read_bytes()).hexdigest()==h,f
with ZipFile(P/'R82-import-compatibility.zip') as s:
    assert s.testzip() is None
    for f in ('launch_r82.py','R82-import-compatibility.json'):
        assert s.read(f)==(P/f).read_bytes(),f
    D=json.loads(s.read('R82-import-compatibility.json'))
assert D['untouched_R82_protocol_sha256']==A['R82-protocol-frozen.zip'] and not D['development_or_test_opened']
assert sha256((P.parent/'r50'/'r50.py').read_bytes()).hexdigest()==D['required_original_r50_module_sha256']
with ZipFile(P/'R82-fixture-hook-restoration.zip') as s:
    assert s.testzip() is None
    for f in ('launch_r82_v2.py','R82-fixture-hook-restoration.json'):
        assert s.read(f)==(P/f).read_bytes(),f
    R=json.loads(s.read('R82-fixture-hook-restoration.json'))
assert R['parent_overlay_sha256']==A['R82-import-compatibility.zip']
assert sha256((P/'run_r82.py').read_bytes()).hexdigest()==R['unchanged_runner_sha256']
with ZipFile(P/'R82-qa-origin-normalization.zip') as s:
    assert s.testzip() is None
    for f in ('launch_r82_v3.py','R82-qa-origin-normalization.json'):
        assert s.read(f)==(P/f).read_bytes(),f
    R3=json.loads(s.read('R82-qa-origin-normalization.json'))
assert R3['not_production_model_change'] and R3['preserved_frozen_sha']==A['R82-protocol-frozen.zip']
if len(sys.argv)>1 and sys.argv[1] not in ('preflight','fit-fixture'):
    C=json.loads((P/'R82-cold-origin-parity.json').read_text())
    assert C['qualified_unchanged_other_tests'] and len(C['matches'])==12
    assert sha256((P/'run'/'preflight.json').read_bytes()).hexdigest()==C['preflight_sha256']


print('R82_INTEGRITY_EDGE verified original freeze + execution-only alias',A,flush=True)
if len(sys.argv)>1 and sys.argv[1]=='audit':
    run_path(str(P/'audit_r82.py'),run_name='__main__')
else:run_path(str(P/'launch_r82_v3.py'),run_name='__main__')
