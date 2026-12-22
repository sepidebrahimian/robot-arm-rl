"""Read-only, all-row metrics reconstruction and exact det00/t30 physical parity."""
import io, json, zipfile, hashlib, argparse
from pathlib import Path
import numpy as np
import run96b as r
import policy96b as p
from policy96b import a,t
P=r.P;D=r.D
def fingerprint(*arrays):
    h=hashlib.sha256()
    for x in arrays:
        h.update(str(x.shape).encode());h.update(str(x.dtype).encode());h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def audit(phase):
    r.verify_frozen();parts=r.parts(phase);cases={x['id']:x for x in r.bank(phase)}
    seen=set();count=0;holds=0;substeps=0;probe=0;exact=0;pending={};shards=[]
    for j,block in enumerate(parts):
        path=P/('dev' if phase=='dev' else 'raw')/f'R96b-{phase}-part-{j:03}.zip'
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            m=json.loads(z.read('metadata.json'))
            assert m['frozen_sha']==r.SHA(D/'frozen.json') and m['fits_sha']==r.SHA(D/f'{phase}-fits.json')
            if phase=='test': assert m['selection_sha']==r.SHA(D/'selection.json')
            assert [(x['case_id'],x['arm']) for x in m['rows']]==[(c['id'],k) for c,k,_ in block]
            with np.load(io.BytesIO(z.read('traces.npz')),allow_pickle=False) as data:
                assert set(data.files)=={'physical','controller','plant','residual'}
                T,V,E,U=(data[k] for k in ('physical','controller','plant','residual'))
                assert len(T)==len(V)==len(E)==len(U)==len(m['rows'])
                for i,M in enumerate(m['rows']):
                    cid=M['case_id'];role=M['arm'];assert (cid,role) not in seen;seen.add((cid,role))
                    C=cases[cid]
                    quality=a.quality(C,M,T[i],U[i])
                    assert quality==M['quality'],(phase,j,cid,role)
                    assert M['complete'] and M['steps']==200
                    count+=1;holds+=M['steps'];substeps+=M['n_substeps'];probe+=int(M['archive_exact_replay'])
                    if role in ('deterministic','det_00'):
                        s=fingerprint(T[i],V[i],E[i],U[i])
                        if cid in pending:
                            assert pending.pop(cid)==s,(phase,cid,role);exact+=1
                        else:pending[cid]=s
        shards.append(dict(file=path.name,sha256=r.SHA(path),bytes=path.stat().st_size,rows=len(block)))
        if j%20==0:print('AUDIT',phase,j+1,len(parts),count,flush=True)
    assert not pending and exact==len(cases)
    out=dict(phase=phase,completed=count,holds=holds,substeps=substeps,exact_prefix_audited_during_run=probe,all_row_metrics_exact=True,all_det00_t30_arrays_exact_pairs=exact,parts=shards,physical_simulations_this_audit=0)
    t.jsonsave(D/f'R96b-{phase}-raw-audit.json',out);print('DONE',phase,count,holds,substeps,exact,flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('phase',choices=['dev','test']);a0=q.parse_args();audit(a0.phase)
