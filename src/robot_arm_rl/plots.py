"""Rebuild paired study tables and figures from a verified S09 artifact."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M=("ct","ddpg_nominal","ddpg_randomized")
LABEL=("Computed torque","DDPG nominal","DDPG randomized")
SEEDS=(11,22,33)
COLORS=("#12647d","#af3e51","#694893")
STYLES=("-","--","-.")
SCORE="joint_score_deg"
METRICS=("joint_score_deg","rmse1_deg","rmse2_deg","peak1_deg","peak2_deg","effort_nm2_s","near_limit_pct")

def avg(rows,field):
    values=[float(r[field]) for r in rows if r[field] not in ("",None)]
    return mean(values) if values else None

def summary(values):
    xs=list(values.values())
    ok=[v for v in xs if v is not None]
    return {"by_seed":values,"n":len(ok),"mean":mean(ok) if ok else None,"sd":stdev(ok) if len(ok)>1 else None}

def rate(rows):
    return 100*sum(r["complete"]!="True" for r in rows)/len(rows)

def analyze(rows):
    groups={}
    for row in rows:
        k=(row["method"],row["seed_id"],row["path_id"],row["case_id"])
        groups.setdefault(k,{})[int(row["start_id"])]=row
    overall=[]
    for (method,seed,path,case),runs in sorted(groups.items()):
        entries=list(runs.values())
        overall.append({"method":method,"seed":seed,"path":path,"case":case,"n":len(entries),
                        "completed":sum(x["complete"]=="True" for x in entries),"fail_pct":rate(entries),
                        **{field:avg(entries,field) for field in METRICS}})
    changes=[]
    for (m,s,p,c),v in sorted(groups.items()):
        for dim,left,right in (("vs_A",groups[m,s,p,"A"],v),
                               ("transfer_vs_primary",groups[m,s,"primary",c],groups[m,s,"transfer",c])):
            if dim=="transfer_vs_primary" and p!="primary":
                continue
            subset=[i for i in left if left[i]["complete"]==right[i]["complete"]=="True"]
            changes.append({"method":m,"seed":s,"path":p,"case":c,"comparison":dim,
                            "attempted":len(left),"shared":len(subset),
                            "left_fail_pct":rate(list(left.values())),"right_fail_pct":rate(list(right.values())),
                            "left_own_mean_deg":avg(list(left.values()),SCORE),"right_own_mean_deg":avg(list(right.values()),SCORE),
                            "delta_deg":mean(float(right[i][SCORE])-float(left[i][SCORE]) for i in subset) if subset else None})
    paired=[]
    for seed in SEEDS:
        for path in ("primary","transfer"):
            for case in "ABCDEF":
                maps=[groups[m,("none" if m=="ct" else str(seed)),path,case] for m in M]
                for label,idx in (("R-N",(1,2)),("N-CT",(0,1)),("R-CT",(0,2)),("CT-N-R",(0,1,2))):
                    shared=[i for i in maps[0] if all(maps[j][i]["complete"]=="True" for j in idx)]
                    p={"comparison":label,"seed":seed,"path":path,"case":case,"n":len(maps[0]),"shared":len(shared)}
                    rates={}
                    for j in idx:
                        rates[M[j]]=p[f"{M[j]}_fail_pct"]=rate(list(maps[j].values()))
                        for metric in METRICS:
                            p[f"{M[j]}_{metric}"]=avg([maps[j][i] for i in shared],metric)
                    if len(idx)==2:
                        l,r=(M[j] for j in idx)
                        p["delta_failure_pp"]=rates[r]-rates[l]
                        p["delta_deg"]=p[f"{r}_{SCORE}"]-p[f"{l}_{SCORE}"] if shared else None
                        g="effort_nm2_s"
                        p["delta_effort_nm2_s"]=p[f"{r}_{g}"]-p[f"{l}_{g}"] if shared else None
                    paired.append(p)
    primary={}
    for label in ("R-N","N-CT","R-CT"):
        primary[label]={}
        for field in ("delta_failure_pp","delta_deg","delta_effort_nm2_s"):
            deltas={}
            for seed in SEEDS:
                v=[p[field] for p in paired if p["comparison"]==label and p["path"]=="primary" and
                   p["case"] in "BCD" and p["seed"]==seed]
                assert len(v)==3
                deltas[str(seed)]=mean(v) if all(x is not None for x in v) else None
            primary[label][field]=summary(deltas)
    worst=max((r for r in rows if r["complete"]=="True"),key=lambda r:float(r[SCORE]))
    failed=[{k:r[k] for k in ("method","seed_id","path_id","case_id","start_id","duration_s","reason")}
            for r in rows if r["complete"]!="True"]
    return overall,changes,paired,{"primary":primary,"worst":worst,"failed":failed}

def dump_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",choices=["final"],required=True)
    p.add_argument("--input",type=Path,default=Path("runs/direct-torque-v1/final"))
    p.add_argument("--output",type=Path,default=Path("reports/analysis"))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    figdir=args.output/"figures"; figdir.mkdir(exist_ok=True)
    manifest=json.loads((args.input/"manifest.json").read_text())
    for name in ("episodes.csv","steps.jsonl.gz"):
        payload=(args.input/name).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=manifest[name]["sha256"]:
            raise ValueError(f"S09 source hash mismatch: {name}")
    with (args.input/"episodes.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    full,changes,paired,info=analyze(rows)
    dump_csv(args.output/"per_case.csv",full)
    dump_csv(args.output/"shared.csv",paired)
    dump_csv(args.output/"generalization.csv",changes)
    (args.output/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    plt.rcParams.update({"font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,
                         "svg.hashsalt":"robot-arm-study","axes.titleweight":"bold","figure.facecolor":"white"})
    def save(fig,name):
        fig.tight_layout(rect=(0,0,1,.88) if fig.legends else None)
        svg=figdir/(name+".svg")
        fig.savefig(svg,metadata={"Date":None})
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
        fig.savefig(figdir/(name+".png"),dpi=180)
        plt.close(fig)
    pinned={}
    worst=[]
    w=info["worst"]
    with gzip.open(args.input/"steps.jsonl.gz","rt",encoding="utf-8") as inp:
        for line in inp:
            x=json.loads(line)
            if (x["case_id"],x["path_id"],x["start_id"],x["seed_id"]) in (("D","primary",1,"22"),("D","primary",1,"none")):
                pinned.setdefault(x["method"],[]).append(x)
            if all(str(x[k])==str(w[k]) for k in ("case_id","path_id","start_id","seed_id","method")):
                worst.append(x)
    for name,title,unit in (("tracking","Tracking: preselected primary D, start 1","Angle (deg)"),
                            ("error","Tracking error: primary D, start 1","Error (deg)"),
                            ("torque","Applied torque: primary D, start 1","Torque (N m)")):
        fig,axes=plt.subplots(2,1,figsize=(8,5.6),sharex=True)
        for j,ax in enumerate(axes):
            for m,lab,col,ls in zip(M,LABEL,COLORS,STYLES):
                seq=pinned[m]; ts=[s["t1_s"] for s in seq]
                if name=="tracking": y=np.rad2deg([s["state1_rad_rad_s"][j] for s in seq])
                elif name=="error": y=np.rad2deg([s["q_error_rad"][j] for s in seq])
                else: y=[s["torque_nm"][j] for s in seq]
                ax.plot(ts,y,ls=ls,color=col,label=lab,lw=1.6)
            if name=="tracking": ax.plot(ts,np.rad2deg([s["ref1_rad_rad_s_rad_s2"][j] for s in seq]),
                                       color="#252734",ls=":",lw=1.7,label="Reference")
            if name=="torque":
                for lim in [-[20,8][j],[20,8][j]]: ax.axhline(lim,ls=":",color="#666",lw=1,alpha=.7)
            ax.set_ylabel(unit); ax.set_title(f"Joint {j+1}",loc="left"); ax.grid(alpha=.2)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(0.5,.945),ncol=2,frameon=False)
        axes[-1].set_xlabel("Time (s)"); fig.suptitle(title,fontsize=12,y=.99)
        save(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharex=True)
    base=Path("reports/tables")
    for group,color,ls in zip(("nominal","randomized"),COLORS[1:],STYLES[1:]):
        with (base/(group+"_checkpoints.csv")).open(newline="") as file: vals=list(csv.DictReader(file))
        for seed,marker in zip(SEEDS,("o","s","^")):
            v=[r for r in vals if int(r["seed"])==seed]
            xx=[int(r["step"])//1000 for r in v]
            axes[0].plot(xx,[int(r["failure_count"]) for r in v],ls,color=color,alpha=.8,marker=marker,ms=3,markevery=3,
                         label=f"{group.title()} {seed}")
            axes[1].plot(xx,[float(r["complete_mean_error_deg"]) if r["complete_mean_error_deg"] else np.nan for r in v],ls,color=color,alpha=.8,marker=marker,ms=3,markevery=3)
    for ax,y in zip(axes,("Failed of 12 cases","Mean joint RMSE (deg), completes only")):
        ax.set_ylabel(y); ax.set_xlabel("Training decisions (thousands)"); ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=9,frameon=False,ncol=3,loc="upper center")
    save(fig,"validation")
    fig,ax=plt.subplots(figsize=(8,3.8))
    counts=[sum(r["method"]==m for r in rows) for m in M]
    fails=[sum(r["method"]==m and r["complete"]!="True" for r in rows) for m in M]
    ax.bar(LABEL,np.array(fails)/counts*100,color=COLORS)
    for i,(fail,n) in enumerate(zip(fails,counts)): ax.text(i,fail/n*100+0.07,f"{fail} / {n}",ha="center")
    ax.set_ylim(0,max(1,max(np.array(fails)/counts*100)+.5)); ax.set_ylabel("Failure rate (%)"); ax.set_title("Held-out completion")
    save(fig,"failure")
    fig,axes=plt.subplots(1,2,figsize=(8.6,4.2))
    for j,(key,label) in enumerate((("delta_deg","Joint RMSE difference (deg)"),("delta_effort_nm2_s","Effort difference ((N m)² s)"))):
        for i,comp in enumerate(("R-N","N-CT","R-CT")):
            xs=info["primary"][comp][key]["by_seed"]
            for index,(seed,value) in enumerate(xs.items()):
                if value is not None: axes[j].scatter(i+0.13*(index-1),value,color=COLORS[index],marker=("o","s","^")[index],label=f"Seed {seed}" if i==0 else None)
        axes[j].set_xticks(range(3),["R − N","N − CT","R − CT"]); axes[j].axhline(0,color="#777",lw=1)
        axes[j].set_ylabel(label); axes[j].grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Paired primary B/C/D, equal case weights")
    save(fig,"paired")
    fig,axes=plt.subplots(1,2,figsize=(9,4.3),sharey=True)
    for ax,path in zip(axes,("primary","transfer")):
        regions=("A","E","F")
        for idx,(m,lab,co) in enumerate(zip(M,LABEL,COLORS)):
            for position,k in enumerate(regions):
                items=[r[SCORE] for r in full if r["path"]==path and r["case"]==k and r["method"]==m]
                ax.scatter([position+0.18*(idx-1)]*len(items),items,color=co,marker=("o","s","^")[idx],label=lab if position==0 else None,alpha=.85)
        ax.set_xticks(range(3),regions); ax.set_title(path.capitalize()); ax.set_xlabel("Physical case"); ax.grid(alpha=.2)
    axes[0].set_ylabel("Per-policy joint RMSE (deg)"); axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Nominal conditions, out-of-range mass and endpoint payload")
    save(fig,"generalization")
    fig,ax=plt.subplots(figsize=(8,3.8))
    for j,ls in enumerate(("-","--")):
        ax.plot([x["t1_s"] for x in worst],np.rad2deg([x["q_error_rad"][j] for x in worst]),ls,color=COLORS[j],label=f"Joint {j+1}")
    ax.legend(frameon=False); ax.set(xlabel="Time (s)",ylabel="Error (deg)",
        title=f"Worst complete episode: {w['method']}, {w['path_id']} {w['case_id']}, start {w['start_id']}, seed {w['seed_id']}")
    ax.grid(alpha=.2); save(fig,"worst")
    print(json.dumps(info["primary"],sort_keys=True))
    print("worst",w["method"],w["seed_id"],w["path_id"],w["case_id"],w["start_id"],w[SCORE])

if __name__=="__main__":
    main()
