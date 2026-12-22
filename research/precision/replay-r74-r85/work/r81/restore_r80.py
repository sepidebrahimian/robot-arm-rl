"""Reconstruct the owner-authorized, hashed R80 archive in an empty scratch tree."""
from pathlib import Path,PurePosixPath
from zipfile import ZipFile
from io import BytesIO
from hashlib import sha256
import re, json

P=Path(__file__).resolve().parents[1]
W=P/'work'
core=P/'source'/'R80-reports-and-replay.zip'
total=P/'source'/'R80-results-audited.zip'
assert sha256(core.read_bytes()).hexdigest()=='de2bf98523723bfd727c389aa0e29bab62c300750883adad0875469a3278884c'
assert sha256(total.read_bytes()).hexdigest()=='a2fa45325b36efe6034ce7735a88642a209806eb506b7e5b4ffdd45aa9444dba'

def put(relative,data):
    q=PurePosixPath(relative);assert not q.is_absolute() and '..' not in q.parts,q
    dest=W.joinpath(*q.parts)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        assert dest.read_bytes()==data, str(dest)
    else:dest.write_bytes(data)

def stage(name):
    m=re.match(r'(R\d+[A-Z]?)-',name)
    assert m, name
    return m.group(1).lower()

def extract(data,name):
    loc=stage(name)
    put((loc+'/' if loc!='r71' else '')+name,data)
    with ZipFile(BytesIO(data)) as z:
        assert z.testzip() is None,name
        for n in z.namelist():
            if n.endswith('/'):continue
            mem=z.read(n)
            if n.startswith('work/'):
                put(n.removeprefix('work/'),mem)
            elif (n.startswith('base/') or '/' not in n) and re.match(r'(base/)?R\d+[A-Z]?-.+\.zip$',n):
                extract(mem,n.split('/')[-1])
            elif n.startswith('run/') or (loc=='r77c' and name=='R77C-trace-compatibility.zip'):
                put(loc+'/'+n,mem)
            else:put(n,mem)

with ZipFile(core) as s:
    assert s.testzip() is None
    extract(s.read('R80-protocol-frozen.zip'),'R80-protocol-frozen.zip')
    extract(s.read('R80-test-locked.zip'),'R80-test-locked.zip')
    extract(s.read('R80-preflight.zip'),'R80-preflight.zip')
    for n in ['run/test-fits.json','run/R80-audit.json','run/R80-summary.json','run/R80-interactions.csv','run/R80-strata.csv']:
        put('r80/'+n,s.read(n))
    man=json.loads(s.read('R80-archive-manifest.json'))
with ZipFile(total) as s:
    assert s.testzip() is None
    for m in man['raw_parts']:
        item=m['filename'];blob=s.read(item)
        assert len(blob)==m['bytes'] and sha256(blob).hexdigest()==m['sha256']
        put('r80/'+item,blob)
print('Restored and byte-verified R80, historical prerequisites and',len(man['raw_parts']),'raw parts, all under the isolated R81 work tree.')
