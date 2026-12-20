from pathlib import Path
import csv,json,gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;D=P/'run'
def js(p):return json.loads(Path(p).read_text())
L=js(D/'lock.json');R=js(D/'rest-scores.json')+js(D/'moving-scores.json')
arms=['dob','frozen','scalar','nominal','rate','robust','robust_rate']; tiers=['rest','moving']; kinds=['tipUp','tipDown','viscUp','viscDown','bothUp','bothDown']
strata=[f'{p}-{n}' for p in kinds for n in ('mild','stress')]
groups=['change','sham','tip','visc','both',*kinds,*strata,'sham0','shamL']
names=dict(dob='DOB',frozen='R57',scalar='Scalar fixed',nominal='Nominal',rate='Rate only',robust='Robust only',robust_rate='Robust + rate')
keys=['late','early','early_error_peak','rmse','effort','peak','near','torque_rms','alpha_mean']
def in_group(c,g):
 p=c['plant']
 return g=='change' and p in kinds or g=='sham' and p.startswith('sham') or g in ('tip','visc','both') and p.startswith(g) or g in (p,p+'-'+c['noise'])
def stats(rows):
 m=[q['score'] for q in rows];ok=[x for x in m if x['complete']]
 def avg(k):
  q=[x[k] for x in ok if x[k] is not None];return np.mean(q,axis=0).tolist() if q else None
 return dict(n=len(m),complete=len(ok),cal_complete=sum(r['cal']['complete'] for r in rows),sustained=sum(x['sustained'] for x in ok),finish=sum(x['finish_band'] for x in ok),**{k:avg(k) for k in keys})
M={t:{a:{g:stats([r for r in R if r['case']['tier']==t and r['arm']==a and in_group(r['case'],g)]) for g in groups} for a in arms} for t in tiers}
def within(a,b,k,lim):
 return a[k] is not None and b[k] is not None and bool(np.all(np.asarray(a[k])<=np.asarray(b[k])+lim))
def effort(a,b):
 return a['effort'] is not None and b['effort'] is not None and bool(np.all(np.array(a['effort'])<=np.array(b['effort'])*1.05))
F=('nominal','rate','robust','robust_rate')
def gates(m,arm):
 a=m[arm]['change'];h=m[arm]['sham']; refs=('nominal','scalar')
 return dict(complete=all(z['complete']==z['cal_complete']==z['n'] for u in (arm,*refs) for z in (m[u]['change'],m[u]['sham'])),
  shoulder=all(a['late'][0]<=m[r]['change']['late'][0]+.10 for r in refs),
  elbow=all(a['late'][1]<=min(m[r]['change']['late'][1]-.10,.9*m[r]['change']['late'][1]) for r in refs),
  sustained=a['sustained']>=max(.75*a['n'],*[m[r]['change']['sustained'] for r in refs]),
  finish=all(a['finish']>=m[r]['change']['finish'] for r in refs),
  strata=all(within(m[arm][k],m[r][k],'late',.10) for k in strata for r in refs),
  sham=all(within(h,m[r]['sham'],'late',.15) and effort(h,m[r]['sham']) for r in refs),
  effort=all(effort(a,m[r]['change']) for r in refs))
G={t:{a:gates(M[t],a) for a in F[1:]} for t in tiers}
idx={(r['case']['id'],r['arm']):r['score'] for r in R}
switch={}
for t in tiers:
 q={}
 for line in gzip.open(D/f'{t}.jsonl.gz','rt'):
  r0=json.loads(line);arm=r0['arm']
  if arm not in F:continue
  if '-sham' in r0['id']:key='sham'
  elif '-tipDown-' in r0['id']:key='tipDown'
  else:key='other'
  a=np.array([v['alpha'][0] for v in r0['tr']]);p=np.array([v['prediction'][1] for v in r0['tr']]);u=np.array([v['u'] for v in r0['tr']])
  w=np.abs(np.diff(a,prepend=.125)); gust=np.abs(np.diff(u,axis=0))
  k=[L['choices'].index(j) for j in a.tolist()];taken=p[np.arange(len(a)),:,k]
  row=q.setdefault((arm,key),dict(n=0,bins=[0]*5,changes=0,large=0,max_jump=0.,model=[],du=[]))
  row['n']+=len(a);row['bins']=[x+int(np.count_nonzero(a==v)) for x,v in zip(row['bins'],L['choices'])]
  row['changes']+=int(np.sum(w>1e-10));row['large']+=int(np.sum(w>=.5));row['max_jump']=max(row['max_jump'],float(w.max()))
  row['model'].extend(np.c_[taken[:,0],np.max(taken,axis=1)].tolist());row['du'].extend(gust.tolist())
 switch[t]={}
 for (a,k),v in q.items():
  v['model_cost_mean']=np.mean(v.pop('model'),axis=0).tolist();du=v.pop('du')
  v['torque_jump_p95']=np.quantile(du,.95,axis=0).tolist();v['torque_jump_max']=np.max(du,axis=0).tolist()
  switch[t].setdefault(a,{})[k]=v
contrast={}
for t in tiers:
 contrast[t]={}
 for g in groups:
  v=np.asarray([M[t][a][g]['late'] for a in F])
  robust=.5*(v[2]-v[0]+v[3]-v[1]); rate=.5*(v[1]-v[0]+v[3]-v[2]); interact=v[3]-v[2]-v[1]+v[0]
  contrast[t][g]=dict(robust=robust.tolist(),rate=rate.tolist(),interaction=interact.tolist())
(P/'R69-summary.json').write_text(json.dumps(dict(metrics=M,gates=G,factorial=contrast,switch=switch,choices=L['choices']),indent=2))
with (P/'R69-by-stratum.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tier','arm','group','attempts','complete','sustained','finish',*[f'{k}_J{j}' for k in keys for j in (1,2)]])
 for t in tiers:
  for a in arms:
   for g in groups:
    x=M[t][a][g];w.writerow([t,a,g,x['n'],x['complete'],x['sustained'],x['finish'],*[y for k in keys for y in (x[k] or [None,None])]])
with (P/'R69-cases.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['id','tier','type','noise','arm','complete','reason','sustained','finish',*[f'{k}_J{j}' for k in keys for j in (1,2)]])
 for r in R:
  c=r['case'];x=r['score'];w.writerow([c['id'],c['tier'],c['plant'],c['noise'],r['arm'],x['complete'],x['end'],x['sustained'],x['finish_band'],*[y for k in keys for y in (x[k] or [None,None])]])
fig,ax=plt.subplots(2,3,figsize=(14,7),layout='constrained')
fig.suptitle('R69 | Same torque limits, worst-tip score vs. adjacent-weight rate cap',weight='bold',fontsize=17)
for t,row in zip(tiers,ax):
 for j,a in enumerate(row):
  label=('Shoulder late RMSE (deg)','Elbow late RMSE (deg)','Sustained fraction')[j]
  v=[M[t][k]['change']['late'][j] if j<2 else M[t][k]['change']['sustained']/M[t][k]['change']['n'] for k in F]
  a.bar(range(4),v,color=['#607891','#af793f','#817f99','#007e75','#497cba'])
  for i,q in enumerate(v):a.text(i,q+max(v)*.018,f'{q:.3f}',ha='center',fontsize=8)
  a.set_xticks(range(4),[names[k] for k in F],rotation=14);a.set_title(t.capitalize()+' / '+label);a.spines[['top','right']].set_visible(False)
  a.set_ylim(0,1.10 if j==2 else max(v)*1.18)
  if j==2:a.axhline(.75,color='#9d3441',lw=1,ls='--',label='75% floor');a.legend(fontsize=8,loc='lower right')
for ext in ('svg','png','pdf'):fig.savefig(P/f'R69-blend.{ext}',dpi=180)
ch={ 'complete':'تکمیل همه اجراها و کالیبراسیون‌ها','shoulder':'شانه','elbow':'حداقل مزیت آرنج','sustained':'بازیابی پایدار','finish':'بازیابی انتهایی','strata':'محافظ نوع تغییر و نویز','sham':'حالت شاهد','effort':'هزینه گشتاور'}
r=f"""# R69 | دو آزمون جدا برای پیش‌بین: عدم‌قطعیت تخمین بار و سرعت تغییر وزن

در R68 میانگین خطای آرنج بهبود یافت، اما زیرگروه کم‌شدن بار و تغییر سریع وزن نیاز به بررسی داشت. R69 دو تغییر را جداگانه و با هم آزمود. اول، به‌جای امتیاز مدل اسمی روی بدترین امتیازِ سه مدل تصمیم می‌گیریم: جرم نوکِ تخمینی و همان تخمین ±۰٫۱۰ کیلوگرم، با محدودیت ۰ تا ۰٫۵۵. این سه نقطه نمونه‌اند، نه پوشش تضمین‌شده. دوم، وزن انتخابی نسبت به گام قبلی حداکثر ۰٫۲۵ عوض می‌شود. این قید روی **وزن** است، نه تغییر گشتاور؛ تغییر گشتاور واقعی جدا ثبت شده است.

- دو عامل به‌ترتیب چهار حالت می‌دهند: اسمی و آزاد، فقط محدودیت تغییر، فقط بدترین مدل، و هردو. در هر چهار حالت افق ۸۰ میلی‌ثانیه، مسیر فرمان معلوم، مدل تخمینی علّی و حد گشتاور R68 ثابت است. هیچ آموزش، استفاده از برچسب آزمایش یا نشتی از آیندهٔ فیزیکی نداریم.
- ۳۲ سناریوی تازه: در هر وضعیت ۱۲ تغییر (بار، اصطکاک ویسکوز و هردو، در دو جهت و دو سطح نویز) و ۴ شاهد. برای هر زیرگروه نوع×جهت×نویز تنها یک سناریو داریم؛ نتیجهٔ زیرگروه ناظر به همین نمونه است، نه برآورد توزیع. شاهدهای سکون/حرکت رخداد واقعی ندارند و برای یک جفت، مسیر و نوار نویز مشترک است؛ دو شاهد مستقل شمرده نمی‌شوند.
- معیار ارتقا نیاز دارد از هر دو خط‌مبنا، پیش‌بین اسمی و ترکیب ثابت ۰٫۱۲۵، دست‌کم ۱۰٪ و ۰٫۱۰ درجه در آرنج بهتر باشد و حفاظت از شانه، حالت شاهد، بازیابی، نوع عدم‌قطعیت و تلاش هر مفصل را نگه دارد. دو سر ترکیب هم برای تفسیر گزارش شده‌اند.

| وضعیت | روش | RMSE دیرهنگام شانه / آرنج (درجه) | بیشینهٔ زودهنگام آرنج (درجه) | بازیابی پایدار | باند پایان | تکمیل تغییر |
|---|---|---:|---:|---:|---:|---:|
"""
for t in tiers:
 for a in arms:
  x=M[t][a]['change'];j=' / '.join(f'{v:.3f}' for v in x['late']);r+=f"| {t} | {names[a]} | {j} | {x['early_error_peak'][1]:.3f} | {x['sustained']}/{x['n']} | {x['finish']}/{x['n']} | {x['complete']}/{x['n']} |\n"
for t in tiers:
 r+=f"\n**{t}:** اثر متوسط بدترین‌مدل، محدودیت تغییر، و برهم‌کنش هر دو در آرنج: {contrast[t]['change']['robust'][1]:+.3f}°، {contrast[t]['change']['rate'][1]:+.3f}°، {contrast[t]['change']['interaction'][1]:+.3f}°. منفی به معنی خطای کمتر است. در کم‌شدن بار: {contrast[t]['tipDown']['robust'][1]:+.3f}°، {contrast[t]['tipDown']['rate'][1]:+.3f}°، {contrast[t]['tipDown']['interaction'][1]:+.3f}°.\n"
 for a,g in G[t].items():r+=f"- {names[a]}: {'قبول' if all(g.values()) else 'رد'}؛ معیارهای رد: {', '.join(ch[k] for k,v in g.items() if not v) or 'هیچ‌کدام'}.\n"
r+='\n## تغییر وزن، گشتاور و هزینهٔ پیش‌بینی\n'
for t in tiers:
 for a,by in switch[t].items():
  z=[by[x] for x in ('tipDown','other')];jump=sum(x['large'] for x in z);sw=sum(x['changes'] for x in z)
  k=by['tipDown'];raw=k['model_cost_mean']
  r+=f"- {t} / {names[a]}: {sw} تغییر وزن در تغییرات واقعی و {jump} جهش ≥۰٫۵؛ در کم‌شدن بار هزینهٔ پیش‌بینی‌شدهٔ اسمی / بدترین نمونه {raw[0]:.4f}/{raw[1]:.4f} و صدک ۹۵ تغییر واقعی گشتاور شانه / آرنج {k['torque_jump_p95'][0]:.3f}/{k['torque_jump_p95'][1]:.3f} نیوتن‌متر.\n"
r+='\nمدل‌ها را فقط در پیش‌بینی تغییر دادیم، نه در وزن واقعی بار، نه در سقف گشتاور، و نه در دو نامزد اصلاح. اثر منفی یا مثبت این آزمایش تضمین پایداری، پوشش عدم‌قطعیت، نتیجهٔ سخت‌افزار یا بهبود یادگیری تقویتی نیست.\n\n'
r+='ممیزی مستقل: '+(P/'audit.log').read_text().strip()+'\n'
(P/'R69-گزارش.md').write_text(r)
print(json.dumps(dict(gates=G,factorial={t:contrast[t]['change'] for t in tiers}),indent=1))
