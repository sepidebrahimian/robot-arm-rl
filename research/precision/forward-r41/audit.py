"""Audit matched RMSE/native reward of frozen S09 from immutable owner-private raw archives."""
import argparse,csv,gzip,hashlib,json,itertools
from pathlib import Path
from zipfile import ZipFile
import numpy as np
P=Path(__file__).resolve().parent
SHAS={
 '993e757eca35566d2f21710076e1e44966d330416b62730108d965776e49d86d',
 '09e459f9cb8daaa6495702742147512c8bca82afddcb889621326f9ba5ed438c',
 '419593731a28fa58c34918978c37d49856987ebe433d94db67d8c86e5556d1d2',
 '9e99614fdbcbbea639ae1387a76b2437d12b31ce2ecdbdf122b714e50c0b115a'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,z):p.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
def key(e):
 return (e['method'],str(e['seed_id']),e['path_id'],e['case_id'],int(e['start_id']))
def direction(s):
 return 0 if abs(s)<1e-10 else 1 if s>0 else -1
def audit(zips,csv_file):
 assert {sha(z) for z in zips}==SHAS and len(zips)==4
 archived={key(x):x for x in csv.DictReader(Path(csv_file).open())}
 assert len(archived)==840
 table={};max_error=0.;steps=0;g=.99**np.arange(200)
 for z in zips:
  with ZipFile(z) as fin:
   for p in fin.namelist():
    if not p.endswith('.json.gz'):continue
    a=json.loads(gzip.decompress(fin.read(p)));row=a['episode'];r=a['steps'];k=key(row)
    assert k not in table and len(r)==200 and key(r[0])==k and all(key(x)==k for x in r)
    assert not any(x['terminated'] for x in r) and sum(x['truncated'] for x in r)==1 and r[-1]['reason']=='time_limit'
    assert [x['decision_idx'] for x in r]==list(range(1,201))
    q=np.array([x['q_error_rad'] for x in r]);v=np.array([x['dq_error_rad_s'] for x in r])
    u=np.array([x['action_applied'] for x in r]);t=np.array([x['torque_nm'] for x in r])
    assert np.max(abs(t-u*np.array([20,8])))<1e-12
    E,V,U=[np.mean(y*y,axis=1) for y in (q/.35,v/2.,u)]
    np.testing.assert_allclose(np.stack((E,V,U),axis=1),[[x['reward_terms'][s] for s in ('E','V','U')] for x in r],rtol=0,atol=1e-10)
    tr=np.exp(-E-.1*V);cost=.02*U;raw=tr-cost
    max_error=max(max_error,float(np.max(abs(raw-[x['reward'] for x in r]))));assert max_error<1e-12
    sj=np.sqrt(np.mean(np.rad2deg(q)**2,axis=0));src=archived[k]
    dt=np.array([x['t1_s']-x['t0_s'] for x in r]);eff=dt@np.sum(t*t,axis=1)
    for name,val in [('rmse1_deg',sj[0]),('rmse2_deg',sj[1]),('joint_score_deg',sj.mean()),('return',raw.sum()),('effort_nm2_s',eff)]:
     assert abs(float(src[name])-val)<1e-10
    table[k]=dict(rmse=float(sj.mean()),joints=sj.tolist(),return_native=float(raw.sum()),discounted=float(g@raw),
                  tracking=float(tr.sum()),penalty=float(cost.sum()),effort=float(eff))
    steps+=len(r)
 assert set(table)==set(archived) and steps==168000
 pairs=[]
 for key1,r in sorted(table.items()):
  m,s,path,case,n=key1
  if m=='ct':continue
  comparisons=[('ct',('ct','none',path,case,n))]
  if m=='ddpg_randomized':comparisons+=[('paired_nominal',('ddpg_nominal',s,path,case,n))]
  for comp,key0 in comparisons:
   b=table[key0];dt={h:r[h]-b[h] for h in ('rmse','return_native','discounted','tracking','penalty','effort')}
   pairs.append(dict(method=m,seed=s,path=path,case=case,start=n,base=comp,delta=dt,
      rmse_win=direction(-dt['rmse']),ret_win=direction(dt['return_native']),discounted_win=direction(dt['discounted'])))
 assert len(pairs)==1080
 def summar(z):
  n=len(z);assert n
  return dict(n=n,rl_rmse_wins=sum(x['rmse_win']==1 for x in z),rl_native_return_wins=sum(x['ret_win']==1 for x in z),
     rl_discounted_wins=sum(x['discounted_win']==1 for x in z),native_aligned=sum(x['rmse_win']==x['ret_win']!=0 for x in z),
     discount_aligned=sum(x['rmse_win']==x['discounted_win']!=0 for x in z),
     any_tie=sum(0 in (x['rmse_win'],x['ret_win'],x['discounted_win']) for x in z),
     mean_delta={k:float(np.mean([x['delta'][k] for x in z])) for k in z[0]['delta']})
 out={}
 for comp in ('ct','paired_nominal'):
  z=[r for r in pairs if r['base']==comp]
  rows={}
  for route in sorted({x['path'] for x in z}):
   for fam in 'ABCDEF':
    rows[route+'-'+fam]=summar([x for x in z if x['path']==route and x['case']==fam])
  out[comp]=dict(all=summar(z),primary_BCD=summar([x for x in z if x['path']=='primary' and x['case'] in 'BCD']),by_case_route=rows)
 save(P/'summary.json',dict(episodes=len(table),steps=steps,max_point_reward_replay_error=max_error,compares=out))
 save(P/'episodes.json',[dict(method=k[0],seed=k[1],path=k[2],case=k[3],start=k[4],**v) for k,v in sorted(table.items())])
 save(P/'pairs.json',pairs)
 print(json.dumps({k:{g:d[g] for g in ('all','primary_BCD')} for k,d in out.items()},indent=2))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--csv',required=True,type=Path);a.add_argument('zips',nargs=4,type=Path)
 v=a.parse_args();audit(v.zips,v.csv)
