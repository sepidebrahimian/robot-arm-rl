"""Lossless serialization fix for frozen R42 output; no reruns or formula changes."""
import json
from pathlib import Path
import numpy as np
from run_map import P,locked,summarize,models
out=P/'run'
assert locked(out)==json.loads((out/'freeze.json').read_text())
rows=json.loads((out/'episodes.json').read_text())
assert len(rows)==60 and all(len(x['arms'])==8 for x in rows)
def convert(o):
 if isinstance(o,np.generic):return o.item()
 raise TypeError(type(o).__name__)
data=summarize(rows,('ct','adaptive',*models()))
(out/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False,default=convert)+'\n')
