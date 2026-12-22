"""Draft archive-only physical residual/total torque variation accounting. No simulation import."""
from pathlib import Path
import csv, json, zipfile, io, hashlib, argparse
import numpy as np
P=Path(__file__).resolve().parent;W=P.parent;D=P/'run';R=W/'r97'
DT=.02
def sha(x):
    h=hashlib.sha256()
    with Path(x).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def geom(a,L,H,ray):
    return (a*np.where(a>=0,H,-L))[:,None]*ray
def symmetric(a,L,H,ray):
    a0,a1=a[:-1],a[1:];l0,l1=L[:-1],L[1:];h0,h1=H[:-1],H[1:];b0,b1=ray[:-1],ray[1:]
    f00=geom(a0,l0,h0,b0);f11=geom(a1,l1,h1,b1)
    f01=geom(a0,l1,h1,b1);f10=geom(a1,l0,h0,b0)
    A=.5*((f11-f01)+(f10-f00));G=.5*((f11-f10)+(f01-f00))
    return A,G,f11-f00
def build_row(M,T,U,Z):
    n=M['steps'];assert n==200 and M['complete']
    T=T[:n];U=U[:n];Z=Z[:n]
    issued=T[:,7:9];deliv=T[:,17:19];base=U[:,6:8];res=U[:,8:10]
    a=U[:,0];lo=U[:,4];hi=U[:,5];ray=U[:,2:4];unround=geom(a,lo,hi,ray)
    assert np.max(abs(issued-(base+res)))<1e-12
    assert np.max(abs(res-unround))<1e-12
    np.testing.assert_allclose(U[:,1],a*np.where(a>=0,hi,-lo),rtol=0,atol=1e-14)
    origin=T[:,19].astype(int);assert np.array_equal(origin,np.maximum(np.arange(n)-M['delay'],-1))
    v=origin>=0;Db=np.zeros_like(base);Dr=np.zeros_like(res);Du=np.zeros_like(issued)
    Db[v]=base[origin[v]];Dr[v]=res[origin[v]];Du[v]=issued[origin[v]]
    assert np.array_equal(Du,deliv)
    assert np.max(abs(deliv-(Db+Dr)))<1e-12
    A,G,delta=symmetric(a,lo,hi,ray);assert np.max(abs(A+G-delta))<1e-12
    assert np.max(abs(A+G-np.diff(res,axis=0)))<1e-12
    def terms(t,b,r):
        dx,db,dr=(np.diff(x,axis=0) for x in (t,b,r));assert np.max(abs(dx-db-dr))<1e-12
        z=(dx*dx,db*db,dr*dr,2*db*dr)
        assert np.max(abs(z[0]-z[1]-z[2]-z[3]))<1e-10
        return dx,db,dr,z
    terms_data={'issued':terms(issued,base,res),'delivered':terms(deliv,Db,Dr)}
    for sig,(dx,db,dr,z) in terms_data.items():
        q=M['quality']['controls'][sig];np.testing.assert_allclose(np.mean(abs(dx),axis=0),q['chatter_Nm_per_hold'],rtol=0,atol=1e-14)
        np.testing.assert_allclose(np.quantile(abs(dx)/DT,.95,axis=0),q['p95_rate_Nm_per_s'],rtol=0,atol=1e-12)
    if np.isfinite(Z).all():
        assert np.array_equal(Z[:,2],a)
        clip=np.abs(Z[:,3])>1e-14;proposal=Z[:,0]
    else:
        assert np.isnan(Z).all();clip=np.zeros(n,dtype=bool);proposal=a
    event=M['event_step'];k=np.arange(n)
    early=(k>=event)&(k<event+15);late=(k>=event+15)&(k<event+35);tail=(k>=event+35)
    result=[]
    for j in (0,1):
        row=dict(case=M['case_id'],arm=M['arm'],route=M['route'],posture=M['posture'],noise=M['noise'],delay=M['delay'],group=M['group'],terminal=M['quality']['terminal_band'],joint=j+1,clipped_fraction=float(clip.mean()),clipped_early=float(clip[early].mean()),clipped_late=float(clip[late].mean()),clipped_tail=float(clip[tail].mean()) if tail.any() else None,mean_proposal=float(proposal.mean()),mean_abs_proposal=float(abs(proposal).mean()),mean_submitted=float(a.mean()),mean_abs_submitted=float(abs(a).mean()),signed_residual=float(res[:,j].mean()),abs_residual=float(abs(res[:,j]).mean()),signed_residual_late=float(res[late,j].mean()),abs_residual_late=float(abs(res[late,j]).mean()),signed_residual_tail=float(res[tail,j].mean()) if tail.any() else None,abs_residual_tail=float(abs(res[tail,j]).mean()) if tail.any() else None)
        for sig,(dx,db,dr,z) in terms_data.items():
            for k0,arr in zip(('total','base','residual','cross'),z):row[sig+'_'+k0+'_ms']=float(arr[:,j].mean())
            for k0,arr in [('total',dx),('base',db),('residual',dr)]:
                row[sig+'_'+k0+'_chatter']=float(abs(arr[:,j]).mean())
                row[sig+'_'+k0+'_p95_rate']=float(np.quantile(abs(arr[:,j])/DT,.95))
        row.update(geometry_action_ms=float(np.mean(A[:,j]**2)),geometry_change_ms=float(np.mean(G[:,j]**2)),geometry_cross_ms=float(np.mean(2*A[:,j]*G[:,j])),geometry_total_ms=float(np.mean(delta[:,j]**2)),geometry_action_chatter=float(np.mean(abs(A[:,j]))),geometry_change_chatter=float(np.mean(abs(G[:,j]))))
        result.append(row)
    checks=dict(total_residual_max_error=float(np.max(abs(issued-base-res))),symmetric_max_error=float(np.max(abs(A+G-delta))),physical_rounding_max_error=float(np.max(abs(res-unround))))
    return result,checks
def selftest():
    a=np.array([0.,.5,-.4,.8,-1.]);L=np.array([-.6,-.3,-.4,-.6,-.45]);H=np.array([.6,.6,.2,.4,.6]);ray=np.column_stack(([.1,.2,-.4,.8,.2],np.ones(5)))
    A,G,D=symmetric(a,L,H,ray);np.testing.assert_allclose(A+G,D,atol=1e-14,rtol=0)
    x,y,z=symmetric(a,np.repeat(-.6,5),np.repeat(.6,5),np.column_stack((np.repeat(.3,5),np.ones(5))))
    assert np.max(abs(y))<1e-14;np.testing.assert_allclose(x,z,atol=1e-14)
    x,y,z=symmetric(np.repeat(.5,5),L,H,ray)
    assert np.max(abs(x))<1e-14;np.testing.assert_allclose(y,z,atol=1e-14)
    print('ALGEBRA_ONLY_PASS')
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('action',choices=['selftest']);args=q.parse_args()
    selftest()
