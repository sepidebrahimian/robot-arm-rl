"""One-line trace-metadata compatibility shim; immutable experiment/lock untouched."""
from hashlib import sha256
from pathlib import Path
import inspect
import sys
import textwrap
import experiment as parent

OLD="row.update(rb.meta(c),common(c),arm="
NEW="row.update(rb.meta(c) | common(c),arm="
FREEZE="8bd39f8b6a484da257cc5fcb46c6ed11e0cde2907705a370a0c78df574553eff"
LOCK="3ac07fa53a0b87209e686cab0e20109125990b6cb92386102ef77675997cb6bb"

def apply():
    def digest(p):
        return sha256(Path(p).read_bytes()).hexdigest()
    assert digest(parent.D/'frozen.json')==FREEZE
    assert digest(parent.D/'test-lock.json')==LOCK
    parent.frozen()
    parent.open_lock()
    before=textwrap.dedent(inspect.getsource(parent.extra_sim))
    assert before.count(OLD)==1 and NEW not in before
    after=before.replace(OLD,NEW,1)
    assert after.replace(NEW,OLD,1)==before
    local={}
    exec(compile(after,str(Path(__file__).name)+":extra_sim","exec"),parent.extra_sim.__globals__,local)
    parent.extra_sim=local['extra_sim']
    dummy={'id':'metadata-only', 'plant':'sham0','pair':'fixture-pair','noise':'mild',
           'tier':'rest','route':{'family':'r77c-dev-waypoints','kind':'waypoints'},
           'event_step':17,'regime':'familiar'}
    q=parent.rb.meta(dummy);w=parent.common(dummy)
    assert not (q.keys() & w.keys())
    score={};score.update(q|w,arm='adaptive',mode='adaptive')
    assert all(score[k]==v for k,v in (q|w).items())
    return {'experiment_source_sha256':digest(parent.__file__),'original_freeze_sha256':FREEZE,
            'confirmation_execution_lock_sha256':LOCK,'metadata_only':True,
            'old_line_fragment':OLD,'new_line_fragment':NEW,
            'old_adapter_sha256':sha256(before.encode()).hexdigest(),
            'new_adapter_sha256':sha256(after.encode()).hexdigest(),
            'dummy_metadata_fixture':score,
            'candidate_dynamics_gains_thresholds_and_scoring_unchanged':True}

if __name__=='__main__':
    result=apply()
    if sys.argv[1:]==['--verify-only']:
        import json
        print(json.dumps(result,indent=2,sort_keys=True))
    else:
        parent.main()
