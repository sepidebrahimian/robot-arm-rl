"""Recompute R44A trace metrics, report matched comparisons and archive evidence."""
import argparse,csv,gzip,hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np
from active import P,base,PRIMARY,freeze
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def stream(stage):
    return gzip.open(P/stage/'traces.jsonl.gz','rt')
def recalc(row):
    t=row['trace']; q=np.array([r['q'] for r in t]); u=np.array([r['u'] for r in t])
    dt=np.array([r['dt'] for r in t]); m1=np.array([r['post'][0] for r in t]); ts=np.array([r['t'] for r in t])
    z=np.array([r['z'] for r in t]); ref=base.Route(base.ROUTES[row['case']['route']])
    np.testing.assert_allclose(q,np.array([ref.at(s)[0] for s in ts])-z[:,:2],atol=1e-12,rtol=0.)
    np.testing.assert_allclose(np.diff(np.r_[0.,ts]),dt,atol=1e-15,rtol=0.)
    np.testing.assert_allclose(u,np.clip(np.array([r['raw'] for r in t]),-base.LIMIT,base.LIMIT),atol=1e-13,rtol=0.)
    assert all(not(x['term'] or x['trunc']) for x in t[:-1])
    rmse=np.sqrt(np.mean((q*(180/np.pi))**2,axis=0))
    effort=np.sum(dt[:,None]*u**2,axis=0);near=np.mean(abs(u)>=.99*base.LIMIT,axis=0)
    full=len(t)==200 and t[-1]['trunc'] and not t[-1]['term']
    f=row['metrics'];assert full==f['complete'] and len(t)==f['steps']
    for k,v in [('rmse',rmse),('weighted_effort',effort),('near_limit',near)]:
        np.testing.assert_allclose(v,f[k],atol=1e-10,rtol=0.)
    out=dict(complete=full,steps=len(t),rmse=rmse,effort=effort,near=near)
    for k,z in [('m1lo',m1<=.65+1e-12),('m1hi',m1>=1.4-1e-12)]:
        out[k]=float(np.mean(z));out[k+'_late']=float(np.mean(z[ts>=2])) if (ts>=2).any() else None
        check='m1_lo_cap_fraction' if k=='m1lo' else 'm1_hi_cap_fraction'
        if row['method']!='fixed' and check in f:
            np.testing.assert_allclose(out[k],f[check],atol=1e-15,rtol=0.)
    return out
def key_of(r): return r['case']['id'],r['method']
def archived(path,records):
    errors=0;n=0;exact=0;max_state=0.; archived_caps={}
    with zipfile.ZipFile(path) as z:
        oldlock=json.loads(z.read(next(n for n in z.namelist() if n.endswith('/run/lock.json'))))
        newlock=json.loads((P/'primary/lock.json').read_text())
        for field in ('cases','routes','noise'): assert newlock[field]==oldlock[field]
        with io.TextIOWrapper(gzip.GzipFile(fileobj=z.open(next(n for n in z.namelist() if n.endswith('/run/traces.jsonl.gz'))))) as f,stream('primary') as fresh:
            for a in map(json.loads,f):
                b=json.loads(next(fresh))
                while b['method'] not in PRIMARY[:5]:b=json.loads(next(fresh))
                assert key_of(a)==key_of(b); assert a['case']==b['case']
                n+=1
                xa,xb=a['trace'],b['trace'];assert len(xa)==len(xb)
                sa,sb=np.array([r['z'] for r in xa]),np.array([r['z'] for r in xb])
                max_state=max(max_state,float(np.max(abs(sa-sb))))
                assert np.allclose(sa,sb,atol=1e-10,rtol=0.)
                assert np.allclose(np.array([r['u'] for r in xa]),np.array([r['u'] for r in xb]),atol=1e-10,rtol=0.)
                if xa==xb:exact+=1
                archived_caps[key_of(a)]=recalc(a)
    assert n==660
    return {'archived_rollouts_compared':n,'exact_all_fields':exact,'max_state_difference':max_state},archived_caps

def main():
    a=argparse.ArgumentParser();a.add_argument('--archive-r44',type=Path);args=a.parse_args()
    sources=['primary']+(['sensitivity'] if (P/'sensitivity/rows.json').exists() else [])
    rec={};cases={};arm_order=list(PRIMARY)
    if len(sources)>1:arm_order.append('P5symmetric_active')
    for s in sources:
        o=P/s;lock=json.loads((o/'lock.json').read_text())
        assert lock==json.loads(json.dumps(freeze(lock['arms'])))
        n=0
        with stream(s) as f:
            for l in f:
                r=json.loads(l);k=key_of(r);assert k not in rec
                rec[k]=recalc(r);cases[k[0]]=r['case'];n+=1
        assert n==132*len(lock['arms'])
    old_proof,old_rec=archived(args.archive_r44,rec) if args.archive_r44 else ({'archived_rollouts_compared':0}, {})
    def agg(keys,m):
        v=[rec[k,m] for k in keys]; d=[r for r in v if r['complete']]
        o=dict(attempted=len(v),complete=len(d))
        if not d:return o
        o.update({f:np.mean([r[f] for r in d],axis=0).tolist() for f in ('rmse','effort','near','m1lo','m1hi','m1lo_late','m1hi_late')})
        o['mean_rmse']=float(np.mean(o['rmse']))
        return o
    subsets={g:[k for k,c in cases.items() if c['group']==g] for g in base.FAMILIES}
    subsets['LinkMass_target']=[k for k,c in cases.items() if c['group']=='LinkMass' and c['vals'][:2]==[1.15,.84]]
    for r in base.ROUTES:
        subsets[f'Friction_stress_{r}']=[k for k,c in cases.items() if c['group']=='Friction' and c['route']==r and c['noise']=='stress']
        for n in base.NOISE:
            subsets[f'TipHeavy_{n}_{r}']=[k for k,c in cases.items() if c['group']=='TipHeavy' and c['route']==r and c['noise']==n]
    table={g:{m:agg(keys,m) for m in arm_order} for g,keys in subsets.items()}
    pairs={}
    for m,anchor in [('P5_active','P5'),('P5ridge_active','P5ridge'),('P5symmetric_active','P5ridge_active')]:
        if m not in arm_order:continue
        pairs[m]={}
        for g,keys in subsets.items():
            shared=[k for k in keys if rec[k,m]['complete'] and rec[k,anchor]['complete']]
            pairs[m][g]=dict(n=len(shared),mean_delta=agg(shared,m).get('mean_rmse',0)-agg(shared,anchor).get('mean_rmse',0),
             both_joint_wins=sum(bool(np.all(rec[k,m]['rmse']<rec[k,anchor]['rmse'])) for k in shared))
    gates={}
    for m in arm_order[5:]:
        target=table['LinkMass_target']; main=target[m].get('mean_rmse',1e9)<=target['R14']['mean_rmse']+.05
        fr={k:(table[k][m].get('mean_rmse',1e9)<=table[k]['R14']['mean_rmse']+.15) for k in subsets if k.startswith('Friction_stress')}
        heavy={k:(table[k][m]['complete']==table[k][m]['attempted'] and table[k][m]['mean_rmse']<2 and np.all(np.array(table[k][m]['rmse'])<=table[k]['R14']['rmse']).item()) for k in subsets if k.startswith('TipHeavy_')}
        gates[m]=dict(target=main,friction=fr,heavy=heavy,pass_neon_primary=main and all(fr.values()))
    s=dict(rollouts=len(rec),completed=sum(x['complete'] for x in rec.values()),decisions=sum(x['steps'] for x in rec.values()),
           old_trace_verification=old_proof,table=table,pairs=pairs,gates=gates)
    base.save(P/'summary.json',s)
    with (P/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['subset','method','attempted','complete','joint1_RMSE_deg','joint2_RMSE_deg','mean_RMSE_deg','effort1','effort2','near1','near2','m1_lo','m1_hi','late_m1_lo','late_m1_hi'])
        for g,group in table.items():
            for m,row in group.items():
                w.writerow([g,m,row['attempted'],row['complete'],*row.get('rmse',[None,None]),row.get('mean_rmse'),*row.get('effort',[None,None]),*row.get('near',[None,None]),*[row.get(f) for f in ('m1lo','m1hi','m1lo_late','m1hi_late')]])
    if old_rec:
        with (P/'R44-original-m1-audit.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['case','method','m1_lo','m1_hi','late_m1_lo','late_m1_hi'])
            for (k,m),v in old_rec.items():
                if m!='fixed':w.writerow([k,m,*[v[x] for x in ('m1lo','m1hi','m1lo_late','m1hi_late')]])
    herbs=['LinkMass_target','Friction_stress_Q1','Friction_stress_Q2','TipHeavy'];labels=['Link mass (1.15, 0.84)','Friction stress / Q1','Friction stress / Q2','Heavy tip payload']
    meth=['R14','P5','P5_active','P5ridge','P5ridge_active']+(['P5symmetric_active'] if 'P5symmetric_active' in arm_order else [])
    fig,ax=plt.subplots(figsize=(11,4.6),layout='constrained')
    xs=np.arange(len(herbs));w=.75/len(meth)
    colors=['#49566a','#27718c','#65a5b4','#ca672d','#edac5c','#7451a0']
    for i,m in enumerate(meth):
        ax.bar(xs+(i-(len(meth)-1)/2)*w,[table[h][m]['mean_rmse'] for h in herbs],w,label=m,color=colors[i])
    ax.set_xticks(xs,labels);ax.set_yscale('log');ax.set_ylabel('Mean joint RMSE (deg; log scale)')
    ax.set_title('R44A · Re-solving the lower bound on tip payload')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(loc='upper left',ncol=2)
    for ext in ('png','svg','pdf'):fig.savefig(P/f'R44A-active-bound.{ext}',dpi=150)
    def f(m,g):return table[g][m]['mean_rmse']
    txt=f"""# مرحلهٔ اول نئون | R44A: حل دوباره روی کرانِ بار نوک

## چه چیزی تغییر کرد؟
طرح اصلی ۱۳۲ سناریوی R44، گام زمان، مسیر، نویز، سقف گشتاور، پیشین و جریمه‌ها ثابت‌اند. ابتدا پنج کنترل قبلی و دو مداخله اجرا شدند. تنها تفاوت مداخله: اگر حل ۵×۵ بار منفی بدهد، بار را صفر می‌گذاریم و چهار متغیر باقی‌مانده را دوباره حل می‌کنیم. کلیپ سایر کران‌ها عین قبل است؛ این **حل مقید کامل روی همهٔ کران‌ها** نیست.
در آغاز سرعت واقعی صفر است، ولی سرعت مرجع اولیه هر دو مسیر ممکن است صفر نباشد؛ چون هدف بازاجرای جفت‌شده بود، این تفاوت دست نخورد. در صورت فعال بودن آزمایش حساسیت، تنها جریمهٔ بارِ نسخهٔ منظم‌سازی قوی‌تر هم‌اندازهٔ جریمهٔ دو جرم بند شد.

## نتیجهٔ ممیزی
{s['rollouts']} اجرا، {s['completed']} کامل، {s['decisions']} فرمان. خطا و تلاش گشتاور از ردپای خام مستقل حساب شد. تعداد مقایسهٔ مستقیم با اجرای بایگانی: {old_proof['archived_rollouts_compared']}؛ برای بقیه، ارزیابی روی بازاجرای کد ثابت است. جدول زیر میانگین RMSE دو مفصل به درجه است؛ CSV تعداد تکمیل، خطای هر مفصل، تلاش، نزدیک‌اشباع و کران‌ها را جدا می‌دهد.

| شرایط | R14 | P5 | P5 فعال | P5ridge | P5ridge فعال |
|---|---:|---:|---:|---:|---:|
"""
    for g in herbs:
        txt+='| '+g+' | '+' | '.join(f'{f(m,g):.3f}' for m in ('R14','P5','P5_active','P5ridge','P5ridge_active'))+' |\n'
    txt+='\n### تصمیم از معیار از پیش ثبت‌شده\n'
    for m,g in gates.items():
        txt+=f"- `{m}`: بازیابی دقت در حالت مشخصِ جرم بند {'قبول' if g['target'] else 'رد'}؛ شرط اصطکاک نویزی در هر دو مسیر {'قبول' if all(g['friction'].values()) else 'رد'}؛ شرط بار سنگین {'قبول' if all(g['heavy'].values()) else 'رد'}.\n"
    txt+=f"\n**ممیزی کران:** در خانوادهٔ بار سنگین، R14 در {100*table['TipHeavy']['R14']['m1lo']:.1f}٪ گام‌ها روی کران پایین جرم بند اول بود؛ همین مقدار برای R14 با سقف جرم بند دوم بازتر {100*table['TipHeavy']['R14wide']['m1lo']:.1f}٪ بود. این کسر مستقیماً از هر گام می‌آید، نه از خطای میانگین پارامتر. مقادیر کران بالا و بازهٔ دیرهنگام در CSV آمده‌اند.\n"
    if 'P5symmetric_active' in arm_order:
        txt+="\n**حساسیتِ منظم‌سازی متقارن:** فقط جریمهٔ بار نوک تا مقدار جریمهٔ جرم بندها زیاد شد. میانگین: "+'؛ '.join(f'{g}: {f("P5symmetric_active",g):.3f}°' for g in herbs)+". این اجرای حساسیت برای انتخاب تنظیمات یا جایگزینی خط‌مبنا استفاده نشد.\n"
    txt+="\nاین نتیجه تشخیصی روی شرایط موجود است، نه ارزیابی مستقل یا تأیید سخت‌افزاری. نتیجهٔ R44 اصلی تغییر داده نشد.\n"
    (P/'R44A-گزارش.md').write_text(txt)
    print(json.dumps({k:s[k] for k in ('rollouts','completed','decisions','old_trace_verification','gates')},indent=2))
if __name__=='__main__':main()
