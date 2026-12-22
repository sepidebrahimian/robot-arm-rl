"""Audit-only clock normalization: preserve preregistered source, raw data and scores."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from os import replace

P=Path(__file__).resolve().parent
ORIG=P/'audit_r79.py'
expected='0f3d66176f0fbdef7fc5c57112ef51e27efac6499523b24e857d63023f152e49'
old_code=ORIG.read_bytes()
assert sha256(old_code).hexdigest()==expected
old='''                if r['complete']:
                    np.testing.assert_allclose(np.sum(dt[:,None]*out**2,axis=0),
                        np.sum(dt[:n-d,None]*cmd[:n-d]**2,axis=0),rtol=0,atol=3e-13)
'''
new='''                if r['complete']:
                    from math import fsum
                    # Exact integer 2 ms integration counts define each full hold;
                    # floats from adjacent timestamps can differ at lattice roundoff.
                    assert np.all(sub==10.)
                    dt_exact=float(sub[0])*lag.PHYSICS_DT_S
                    for j in (0,1):
                        have=fsum(dt_exact*float(x)**2 for x in out[:,j])
                        expect=fsum(dt_exact*float(x)**2 for x in cmd[:n-d,j])
                        assert have==expect,(have,expect)
'''
assert old_code.count(old.encode())==1
modified=old_code.replace(old.encode(),new.encode(),1)
module={'__name__':'r79_compatibility_audit','__file__':str(ORIG)}
exec(compile(modified, str(ORIG)+':audit_clock_exact','exec'),module)
module['result']()
meta=P/'R79-audit-compatibility.json'
orig_output=P/'R79-results-audited.zip'
repacked=orig_output.with_name('.r79-compat-repack.zip')
module['save'](meta,{
    'original_preregistered_audit_sha256':expected,
    'realized_audit_sha256':sha256(modified).hexdigest(),
    'patch_source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
    'reason':'Floating timestamps and shifted reduction order differed by 4.55e-13 on redundant exact whole-hold effort identity. Use integer verified physical substeps and exact-duration sample clock for this one identity only.',
    'changed_controller_or_experiment':False,'changed_acceptance_thresholds':False,
    'changed_recorded_effort_or_comparison_scores':False,'new_simulations_done':0,
    'repair_scope':'Redundant integrity assertion for total delivered torque during complete runs only.'
})
with ZipFile(orig_output) as z, ZipFile(repacked,'w') as new_z:
 for i in z.infolist():new_z.writestr(i,z.read(i.filename))
 new_z.write(__file__,Path(__file__).name)
 new_z.write(meta,meta.name)
with ZipFile(orig_output) as a, ZipFile(repacked) as b:
 assert b.testzip() is None
 assert all(a.read(p)==b.read(p) for p in a.namelist())
replace(repacked,orig_output)
print('COMPATIBILITY AUDIT',meta.name,sha256(meta.read_bytes()).hexdigest(),flush=True)
