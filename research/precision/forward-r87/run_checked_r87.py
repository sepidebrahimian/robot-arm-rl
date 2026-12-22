"""Checked QA/archival scalar adapter only; all original policy and analysis code stays frozen."""
from pathlib import Path
import math
import numpy as np
import run_r87 as r
P=Path(__file__).resolve().parent
assert r.sha(P/'run_r87.py')=='f9e5f04516b38fb8846f89f7953d7f87dc3e048f9c060388e024bb855400c486'
assert r.sha(P/'run/frozen.json')=='a8e817002bdc5c441e9b9eacee47fd6153cf3921bff04fe9c0f9c3bc0cdd7e2b'
assert r.sha(P/'R87-protocol-frozen.zip')=='e88aced2b275e871ae9e4e51c7f132aae23539f48b25b21dcee45c8d38128780'
assert r.sha(P/'R87-fixture-block-00.zip')=='a060dc3e7a88e92e4e98f90b5f8832439c378319eb36843f349348c3969a1cad'
original=r.save
def plain(obj):
    if isinstance(obj,dict):return {k:plain(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return type(obj)(plain(v) for v in obj)
    if isinstance(obj,np.integer):
        return int(obj)
    return obj
assert plain({'checks':np.int64(482)})=={'checks':482}
assert type(plain(np.int64(482))) is int
def archive_json(file,data):
    return original(file,plain(data))
r.save=archive_json
if __name__=='__main__':r.main()
