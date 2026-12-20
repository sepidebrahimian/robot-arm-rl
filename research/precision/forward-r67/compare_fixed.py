from pathlib import Path
import gzip,json,itertools
D=Path(__file__).parent/'run'
def stream(p):
 for l in gzip.open(D/p,'rb'):
  x=json.loads(l)
  if x['arm']!='learned':yield l
rest=sum(1 for a,b in itertools.zip_longest(stream('original-rest.jsonl.gz'),stream('rest.jsonl.gz')) if a==b)
assert rest==128 and all(a==b for a,b in itertools.zip_longest(stream('original-rest.jsonl.gz'),stream('rest.jsonl.gz')))
prior=list(stream('interrupted-moving.jsonl.gz'))
assert all(a==b for a,b in zip(prior,stream('moving.jsonl.gz'))) and len(prior)>0
print('EXACT FIXED RAW',rest,len(prior),'episodes; old and corrected arm lines identical byte-for-byte')
