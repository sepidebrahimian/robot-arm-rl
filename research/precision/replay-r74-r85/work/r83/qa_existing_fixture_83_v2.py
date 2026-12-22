"""QA only: retain actual original mutation probe and add independently archived future-event contrast."""
from pathlib import Path
import numpy as np
import run_r83 as R
import qa_existing_fixture_83 as Q

def proof():
    c=R.cases('fixture')[21]
    assert c['group']=='no-change'
    b=next(x for x in R.cases('fixture') if x['pair']==c['pair'] and x['delay']==c['delay'] and x['group']=='load-step')
    assert all(c[j]==b[j] for j in ('before','start_offset','nuisance','event_step','test_seed','cal_seed','route','schedule'))
    assert c['after']==0. and b['after']>0.
    FF=R.load(R.D/'fixture-fits.json')
    assert FF[c['id']]==FF[b['id']]
    l=FF[c['id']]['fit']
    m,x,y=Q.read_existing_fixture(c,l)
    # This second exact row uses the same archived fixtures and the same fit/metadata verification.
    other,xt,yt=read_other(b,l)
    k=38; event=c['event_step']
    assert event>k and m['n']==other['n']==200
    R.s.q.bits(x[:event],xt[:event]);R.s.q.bits(y[:event],yt[:event])
    assert np.max(abs(x[event+1:event+6,3:7]-xt[event+1:event+6,3:7]))>1e-4
    noise=xt.copy();noise[k:,37:41]+=.23
    assert np.max(abs(noise[k:,37:41]-xt[k:,37:41]))>.20
    a,na=R.s.extract(c,l,x,m['n'],stop=k)
    f,nf=R.s.extract(b,l,noise,other['n'],stop=k)
    R.s.q.bits(a,y[:k]);R.s.q.bits(f,yt[:k]);R.s.q.bits(a,f)
    assert na==nf==k
    out=R.D/'fixture-prefix-proof.json'
    assert not out.exists()
    R.save(out,dict(stage='QA-only',original_attempt_assertion='R82 queue82.custody R.ndim==2 / queue step count with QA main hook not installed',
       original_run_qualify_unchanged=True,source_fixture_archives=Q.RAW,
       freeze_sha256=R.sha(R.D/'frozen.json'),prefix_case=c['id'],different_future_load_case=b['id'],shared_event_step=event,
       native_event_after_kg=[c['after'],b['after']],identical_prior_physical_holds=event,
       future_noise_added_to_retained_observation_columns=.23,compared_parity_end_exclusive=k,
       every_measured_prefix_and_shadow_forecast_bit_identical=True,
       applied_any_shadow_result_to_physical_plant=False,both_tapes_confirmed_not_identical_after_future_changes=True))
    print('R83_QA_FUTURE_NOISE_AND_EVENT',k,'unchanged forecast/action prefix; future archived load and changed noise differ',flush=True)

def read_other(c,fit):
    from zipfile import ZipFile
    from io import BytesIO
    import json
    a=[]
    for i,(name,h) in enumerate(Q.RAW.items()):
        p=R.p/name;assert R.sha(p)==h
        with ZipFile(p) as z:
            assert z.testzip() is None
            assert z.read('run/frozen.json')==(R.D/'frozen.json').read_bytes()
            assert z.read('run/fixture-fits.json')==(R.D/'fixture-fits.json').read_bytes()
            assert json.loads(z.read('run/fixture-fits.json'))[c['id']]['fit']==fit
            M=json.loads(z.read(f'run/fixture-{i:02d}.json'))
            for j,row in enumerate(M['rows']):
                if row['id']!=c['id']:continue
                with np.load(BytesIO(z.read(f'run/fixture-{i:02d}-traces.npz')),allow_pickle=False) as t:
                    assert t['keys'][j]==c['id']
                    x=t['physical'][j].copy();y=t['shadow'][j].copy()
                R.ev.verify_path(c,row,x,y)
                a.append((row,x,y))
    assert len(a)==1
    return a[0]

def qualify_then_pack():
    proof();Q.qualify_with_existing_raw()
    R.bundle(R.p/'R83-preflight-and-prefix-proof.zip',[(R.p/'R83-preflight.zip','R83-preflight.zip'),
        (R.D/'fixture-prefix-proof.json','run/fixture-prefix-proof.json'),
        (R.p/'R83-execution-edge-v2.zip','R83-execution-edge-v2.zip')])
