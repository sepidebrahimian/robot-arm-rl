import csv,json,math,sys
from pathlib import Path
from PIL import Image,ImageChops
old,new=map(Path,sys.argv[1:])
def keyed(path, key):
    with path.open(newline="") as f: rows=list(csv.DictReader(f))
    out={tuple(row[c] for c in key):row for row in rows}
    assert len(out)==len(rows)
    return out
keys=("study_id","method","seed_id","path_id","case_id","start_id")
a,b=(keyed(root/"episodes.csv",keys) for root in (old,new))
assert len(a)==840 and a.keys()==b.keys()
max_delta=0.0
fields=(("method","seed_id","path_id","case_id","start_id","complete","n","reason"),
        ("m1_kg","m2_kg","b1_nm_s_rad","b2_nm_s_rad","mp_kg","offset1_deg","offset2_deg","duration_s","return",
         "rmse1_deg","rmse2_deg","peak1_deg","peak2_deg","joint_score_deg","effort_nm2_s","near_limit_pct"))
for k in a:
    for f in fields[0]: assert a[k][f]==b[k][f],(k,f)
    for f in fields[1]:
        if not a[k][f]:
            assert not b[k][f],(k,f)
            continue
        x,y=float(a[k][f]),float(b[k][f])
        assert math.isclose(x,y,rel_tol=1e-5,abs_tol=1e-6),(k,f,x,y)
        max_delta=max(max_delta,abs(x-y))
repo=Path.cwd()
old_a=repo/"reports/analysis"
new_a=new.parent/"analysis"
for filename in ("generalization.csv","per_case.csv","shared.csv","summary.json"):
    assert (old_a/filename).read_bytes()==(new_a/filename).read_bytes(),filename
for p in sorted((old_a/"figures").glob("*.png")):
    with Image.open(p) as x,Image.open(new_a/"figures"/p.name) as y:
        assert x.size==y.size and not ImageChops.difference(x.convert("RGB"),y.convert("RGB")).getbbox(),p.name
    assert p.with_suffix(".svg").read_bytes()==(new_a/"figures"/p.with_suffix(".svg").name).read_bytes(),p.name
print(json.dumps({"episode_keys":len(a),"maximum_absolute_numeric_difference":max_delta,
                  "tolerances":{"relative":1e-5,"absolute":1e-6},
                  "equal_analysis_tables":4,"equal_vector_figures":8,"equal_png_pixels":8},indent=2))
