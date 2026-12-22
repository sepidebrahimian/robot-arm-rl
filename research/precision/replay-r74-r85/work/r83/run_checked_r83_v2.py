"""R83 freeze and scoped QA-only same-prefix probe integrity edge."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import sys
import run_r83 as R
P=Path(__file__).resolve().parent
assert sha256((P/'R83-protocol-frozen.zip').read_bytes()).hexdigest()=='a4ec18a8692f0ffbc12fef60b660ea417554d8204de0f87cb2acf98ca7e92e69'
assert sha256((P/'run/frozen.json').read_bytes()).hexdigest()=='59db856a0c2337e82f50e31cc48819dbffb1f2f2a3f4a592119f9210c4a5220c'
z=P/'R83-qualify-replay-only-v2.zip'
assert sha256(z.read_bytes()).hexdigest()=='137b463c2b2470f89050e7790c46f81d32c488bcba7a140465044385b4f0adfa'
with ZipFile(z) as Z:
    assert Z.testzip() is None and len(Z.namelist())==4
    for s in Z.namelist():assert Z.read(s)==(P/s).read_bytes()
print('R83_INTEGRITY_EDGE exact freeze and QA-only v2 adapter verified',flush=True)
if len(sys.argv)>1 and sys.argv[1]=='qualify':
    import qa_existing_fixture_83_v2 as Q
    Q.qualify_then_pack()
else:
    L=R.fixture_lock()
    assert L['qualified']
    V=R.load(R.D/'fixture-prefix-proof.json')
    assert V['freeze_sha256']==L['freeze_sha256'] and V['every_measured_prefix_and_shadow_forecast_bit_identical']
    assert V['compared_parity_end_exclusive']==38 and V['both_tapes_confirmed_not_identical_after_future_changes']
    R.main()
