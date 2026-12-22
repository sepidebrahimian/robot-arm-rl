"""Lossless transfer for oversized R94 route archives; never runs simulations or scoring."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from io import BytesIO
from hashlib import sha256
import argparse,copy,json,os
import numpy as np

P=Path(__file__).resolve().parent
D=P/'run'
MAX=10_000_000
FIELDS=('physical','controller','plant','residual')
LOCKS=('qualification-lock.json','validation-selection.json','frozen.json')
INFO=('create_system','create_version','extract_version','reserved','flag_bits','volume','external_attr','internal_attr')

def h(f):
    H=sha256()
    with Path(f).open('rb') as s:
        for x in iter(lambda:s.read(1024*1024),b''):H.update(x)
    return H.hexdigest()
def nm(i):return f'R94-test-block-{i:02d}.zip'
def jn(i):return f'run/test-{i:02d}.json'
def rn(i):return f'run/test-{i:02d}-raw.npz'
def kn(i):return f'run/R94-transport-block-{i:02d}.json'
def jj(x):return (json.dumps(x,indent=2,allow_nan=False,sort_keys=True)+'\n').encode()
def rd(p):return json.loads(Path(p).read_bytes())
def bsha(x):return sha256(x).hexdigest()
def zip_original_member_info(z):
    return [{'name':t.filename,'date_time':t.date_time,'comment':t.comment.hex(),'extra':t.extra.hex(),
             'attributes':{k:getattr(t,k) for k in INFO},
             'digest':bsha(z.read(t.filename)), 'unzip_bytes':t.file_size,'method':t.compress_type}
            for t in z.infolist()]
def canon_info(v):
    x=ZipInfo(v['name'],tuple(v['date_time']))
    for k,j in v['attributes'].items():setattr(x,k,j)
    x.comment=bytes.fromhex(v['comment']);x.extra=bytes.fromhex(v['extra'])
    return x
def validate(i):
    Q=P/nm(i);n=Q.stat().st_size
    with ZipFile(Q) as z:
        assert z.testzip() is None
        expected=[jn(i),rn(i),*('run/'+k for k in LOCKS)]
        assert z.namelist()==expected
        M=json.loads(z.read(jn(i)))
        X=sorted(rd(D/'test-cases.json'),key=lambda c:(c['route']['family'],c['delay'],c['pair'],c['stimulus']))
        cases=X[28*i:28*(i+1)]
        assert len(cases)==28 and len({(c['route']['family'],c['delay']) for c in cases})==1
        L=rd(D/'frozen.json'); roles=L['qualification_roles']
        assert M['index']==i and M['source_roles']==roles and len(roles)==9
        pair=[(c['id'],k) for c in cases for k in roles]
        got=[(r['case_id'],r['arm']) for r in M['rows']]
        assert got==pair and len(set(got))==252
        assert M['holdout_fit_sha']==h(D/'test-fits.json')
        assert M['frozen_sha']==h(D/'frozen.json') and M['selection_sha']==h(D/'validation-selection.json')
        for k in LOCKS:assert z.read('run/'+k)==(D/k).read_bytes()
        with np.load(BytesIO(z.read(rn(i))),allow_pickle=False) as NP:
            A={k:NP[k] for k in FIELDS}
        widths=[len(M[k]) for k in ('physical_columns','controller_columns','plant_columns','residual_columns')]
        for (k,a),width in zip(A.items(),widths,strict=True):
            assert a.shape==(252,200,width) and a.dtype==np.dtype(np.float64),k
        I=zip_original_member_info(z)
        C=z.comment.hex()
    return Q,M,A,I,C

def restore(source,idx,target):
    """From independently readable case halves, rebuild exact original ZIP and all bytes."""
    source=Path(source);target=Path(target);i=idx['block'];orig=idx['canonical']
    assert not target.exists() and len(idx['transport_parts'])==2 and orig['bytes']>=MAX
    H=[];parts=[];fixed=None;top=None
    for pz in idx['transport_parts']:
        p=source/pz['name']; assert h(p)==pz['sha256'] and p.stat().st_size==pz['bytes']<MAX
        with ZipFile(p) as z:
            assert z.testzip() is None
            b=json.loads(z.read('route-subset-meta.json'))
            y=b.pop('transport_subset')
            rows=b.pop('rows')
            assert y['row_start']==pz['row_start'] and y['row_end_exclusive']==pz['row_end_exclusive']
            assert y['canonical_sha256']==orig['sha256'] and len(rows)==len(set(r['case_id'] for r in rows))*9==126
            if top is None:top=b
            else:assert b==top
            H.extend(rows)
            q={k:z.read(k) for k in ('run/'+k for k in LOCKS)}
            if fixed is None:fixed=q
            else:assert q==fixed
            with np.load(BytesIO(z.read('route-subset-traces.npz')),allow_pickle=False) as A:
                parts.append({k:A[k] for k in FIELDS})
    assert len(H)==252 and len({(r['case_id'],r['arm']) for r in H})==252
    N=BytesIO();np.savez_compressed(N,**{k:np.concatenate([a[k] for a in parts],axis=0) for k in FIELDS})
    Y={jn(i):jj(top|{'rows':H}),rn(i):N.getvalue(),**fixed}
    assert [v['name'] for v in idx['original_zip_members']]==list(Y)
    t=target.with_suffix('.restore-partial')
    with ZipFile(t,'w',ZIP_DEFLATED,compresslevel=5) as z:
        z.comment=bytes.fromhex(idx['archive_comment_hex'])
        for v in idx['original_zip_members']:
            b=Y[v['name']];assert len(b)==v['unzip_bytes'] and bsha(b)==v['digest'],v['name']
            info=canon_info(v)
            z.writestr(info,b,compress_type=v['method'],compresslevel=5)
    assert h(t)==orig['sha256'] and t.stat().st_size==orig['bytes']
    with ZipFile(t) as z:assert z.testzip() is None
    os.replace(t,target)
    return orig
def index(i):
    f=P/kn(i)
    if f.exists():
        d=rd(f);q=P/d['canonical']['name'];assert h(q)==d['canonical']['sha256']
        for z in d['transport_parts']:
            k=P/z['name'];assert h(k)==z['sha256'] and k.stat().st_size==z['bytes']<MAX
        print('R94_TRANSPORT_ALREADY_VERIFIED',i,d['canonical']['bytes'],len(d['transport_parts']),flush=True)
        return
    q,M,A,I,C=validate(i)
    orig=dict(name=q.name,sha256=h(q),bytes=q.stat().st_size,number_of_rows=252)
    out=dict(block=i,canonical=orig,original_zip_members=I,archive_comment_hex=C,policy_or_score_change=False)
    if orig['bytes']<MAX:
        out.update(transport_parts=[],uses_original_for_transfer=True,byte_reconstruction_verified=True)
    else:
        zs=[]
        for j in range(2):
            lo,hi=j*126,(j+1)*126
            H=M['rows'][lo:hi]
            assert len(H)==126 and len({r['case_id'] for r in H})==14
            m=M|{'rows':H,'transport_subset':dict(row_start=lo,row_end_exclusive=hi,canonical_sha256=orig['sha256'])}
            p=P/f'R94-test-block-{i:02d}-part-{j+1}.zip'
            t=p.with_suffix('.transfer-partial'); assert not p.exists() and not t.exists()
            B=BytesIO();np.savez_compressed(B,**{k:v[lo:hi] for k,v in A.items()})
            with ZipFile(t,'w',ZIP_DEFLATED,compresslevel=5) as z:
                z.writestr('README.txt','One complete case half; 14 cases x all 9 fixed roles. Matching row order in JSON and NPZ. Operational and numeric values are unchanged. Join both using exact R94 transport script and index.\n')
                z.writestr('route-subset-meta.json',jj(m)); z.writestr('route-subset-traces.npz',B.getvalue())
                for k in LOCKS:z.writestr('run/'+k,(D/k).read_bytes())
            assert t.stat().st_size<MAX
            with ZipFile(t) as z: assert z.testzip() is None
            os.replace(t,p)
            zs.append(dict(name=p.name,row_start=lo,row_end_exclusive=hi,bytes=p.stat().st_size,sha256=h(p),individually_readable=True))
        out.update(transport_parts=zs,uses_original_for_transfer=False)
        rebuilt=D/f'rebuild-r94-transport-{i:02d}.zip';restore(P,out,rebuilt)
        assert h(rebuilt)==orig['sha256'];rebuilt.unlink()
        out['byte_reconstruction_verified']=True
    f.write_bytes(jj(out))
    print('R94_TRANSPORT_READY',i,orig['bytes'],[x['bytes'] for x in out['transport_parts']],orig['sha256'],flush=True)
def main():
    q=argparse.ArgumentParser()
    q.add_argument('stage',choices=('index','restore','join-index'));q.add_argument('--block',type=int)
    q.add_argument('--target',type=Path)
    a=q.parse_args()
    if a.stage=='index':assert 0<=a.block<36;index(a.block)
    elif a.stage=='restore':assert 0<=a.block<36;print(restore(P,rd(P/kn(a.block)),a.target))
    else:
        I=[rd(P/kn(i)) for i in range(36)]
        assert all(j['byte_reconstruction_verified'] and not j['policy_or_score_change'] for j in I)
        f=P/'R94-raw-transport-index.json';assert not f.exists()
        f.write_bytes(jj(dict(number_of_canonical_routes=36,packaging_only=True,
            canonical_score_inputs_unchanged=True,transport_disclosure='Some route ZIPs above Drive ingest threshold are retained exactly in owner Library. Drive halves are individually readable with all nine matched roles; paired halves reconstruct original byte for byte.',
            route_blocks=I)))
if __name__=='__main__':main()
