"""Read-only verify original local R99/R100 raw archive and frozen test-lock custody."""
import argparse, hashlib, json
from pathlib import Path
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def main():
    q=argparse.ArgumentParser();q.add_argument('--r99',type=Path,required=True);q.add_argument('--r100',type=Path,required=True);a=q.parse_args()
    r,s=a.r99,a.r100
    m99=load(r/'R99-final-manifest.json');m100=load(s/'R100-final-manifest.json');lock=load(s/'run/R100-qualification-lock.json')
    assert sha(r/'R99-final-manifest.json')==lock['r99_final_manifest_sha']
    assert sha(r/'R99-protocol-frozen.zip')==lock['protocol_zip_sha']
    assert sha(r/'run/test-cases.json')==lock['test_bank_sha']
    assert sha(r/'R99-development-selection.zip')==lock['selection_zip_sha']
    assert sha(r/'run/selection.json')==lock['selection_json_sha']
    assert sha(r/'run/test-fits.json')==lock['independent_fit_sha']
    assert lock['test_bank_locked_before_any_fit'] and lock['actual_test_rollouts_at_lock']==0
    for m,key,folder,count in ((m99,'dev_raw',r/'dev',52),(m100,'test_raw',s/'raw',180)):
        data=m[key];assert len(data)==count and len({z['file'] for z in data})==count
        assert {z['file'] for z in data}=={p.name for p in folder.glob('*.zip')}
        for z in data:assert sha(folder/z['file'])==z['sha256'],z['file']
    print('ARCHIVES AND LOCKS VERIFIED: 52 development and 180 independent raw parts. No simulation executed.')
if __name__=='__main__':main()
