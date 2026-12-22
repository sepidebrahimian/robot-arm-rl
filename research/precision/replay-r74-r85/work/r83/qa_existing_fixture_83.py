"""One QA-only lookup: read already archived fixture for future-row mutation test."""
from zipfile import ZipFile
from io import BytesIO
import json
import numpy as np
import run_r83 as R

RAW={'R83-fixture-block-00.zip':'010eed2365f5f202af24e25ac207ddb7d06ca083a6734e193ccd24bc178a3562',
     'R83-fixture-block-01.zip':'6438e5202b196ce84928541b364a68cb59f691f5be9454a91b85f903790cb1e3'}

def read_existing_fixture(c,fit):
    assert c==R.cases('fixture')[21]
    key=c['id']
    source=None
    for i,(name,h) in enumerate(RAW.items()):
        p=R.p/name;assert R.sha(p)==h
        with ZipFile(p) as z:
            assert z.testzip() is None
            assert z.read('run/frozen.json')==(R.D/'frozen.json').read_bytes()
            assert z.read('run/fixture-fits.json')==(R.D/'fixture-fits.json').read_bytes()
            assert json.loads(z.read('run/fixture-fits.json'))[key]['fit']==fit
            M=json.loads(z.read(f'run/fixture-{i:02d}.json'))
            for j,row in enumerate(M['rows']):
                if row['id']!=key:continue
                assert source is None
                with np.load(BytesIO(z.read(f'run/fixture-{i:02d}-traces.npz')),allow_pickle=False) as t:
                    assert t['keys'][j]==key
                    m=row; x=t['physical'][j].copy();y=t['shadow'][j].copy()
                R.ev.verify_path(c,m,x,y)
                source=(m,x,y)
    assert source is not None and source[0]['complete']
    print('R83_EXISTING_PREFIX_PROBE_INPUT',key,source[0]['n'],'verified committed raw, no new physics',flush=True)
    return source

def qualify_with_existing_raw():
    f=R.s.subject
    R.s.subject=read_existing_fixture
    try:R.qualify()
    finally:R.s.subject=f
