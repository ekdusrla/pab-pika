"""Attribute observed F3 differences using stored results and frozen feature scores."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aggregate import ROOT, BUDGET, csv, digest, read, verify, regression, correlation, plt

REFS = ("uniform", "position", "pab")
ARMS = ("pab", "probe", "uniform", "position")
RNG = np.random.default_rng(41023)

def load_csv(name):
    with (HERE.parent/f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))

def save_csv(name, rows):
    with (HERE/f"{name}.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)

def grouped(rows, key):
    groups=defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups

def vector(rows, key):
    return np.array([float(r[key]) for r in rows])

def share(x):
    return x/x.sum()

def round_budget(x,t):
    result=np.floor(x*t).astype(int)
    result[np.argsort(-x)[:t-result.sum()]]+=1
    return result

def tv(a,b):
    return float(np.abs(a-b).sum()/2)

def ci(d,draws):
    lo,hi=np.percentile(np.mean(np.asarray(d)[draws],axis=1),[2.5,97.5])
    return float(d.mean()),float(lo),float(hi)

def prediction_tables(rows, baseline):
    detail=[]
    for name,rs in [("train_refit",rows["train"]),("test",rows["test"])]:
        for group,value,members in [("all","all",rs), *[
            (key,val,subset) for key in ("level","teacher_level") for val,subset in sorted(grouped(rs,key).items())]]:
            y,p=vector(members,"teacher_level"),vector(members,"probe_raw")
            for method,x in [("probe",p),("train_constant",np.full(len(p),baseline))]:
                detail.append(dict(cohort=name,group=group,value=value,method=method,
                    **regression(y,x),target_sd=float(y.std()),prediction_sd=float(x.std()),
                    target_var=float(y.var()),prediction_var=float(x.var()),
                    bias=float((x-y).mean())))
    save_csv("prediction_calibration",detail)
    rank_rows=[]
    for sample,rs in rows.items():
        for pid,subset in grouped(rs,"id").items():
            for target_key in ("teacher_level","credit"):
                y=vector(subset,target_key)
                if np.ptp(y)==0:
                    continue
                methods={"probe":vector(subset,"probe_raw"),"constant":np.ones(len(y))}
                if sample=="test":
                    methods["position"]=vector(subset,"position_level")
                for method,x in methods.items():
                    ids=np.triu_indices(len(y),1)
                    true,pred=np.sign((y[:,None]-y)[ids]),np.sign((x[:,None]-x)[ids])
                    valid=true!=0
                    rank_rows.append(dict(sample=sample,id=pid,level=subset[0]["level"],target=target_key,
                        predictor=method,spearman=correlation(y,x,stats.spearmanr),
                        top1=int(y[np.argmax(x)]==max(y)),pairs=int(valid.sum()),
                        concordance=float(np.mean(np.where(pred[valid]==0,.5,pred[valid]==true[valid]))),
                        centered_target_sd=float(y.std()),centered_prediction_sd=float(x.std())))
    save_csv("within_problem_rank",rank_rows)
    return detail,rank_rows

def budget_tables(steps):
    all_rows,step_rows=[],[]
    for pid,rows in grouped(steps,"id").items():
        rows=sorted(rows,key=lambda r:int(r["position"]))
        level=int(rows[0]["level"])
        n=len(rows)
        decay=np.arange(n,0,-1,dtype=float)**2
        total=BUDGET[level-1]
        weights=dict(pab=vector(rows,"credit"),probe=vector(rows,"probe_clipped"),
                     uniform=np.ones(n),position=vector(rows,"position_level"))
        raw=vector(rows,"probe_raw")
        initial={arm:share(x) for arm,x in weights.items()}
        adjusted={arm:share(x*decay) for arm,x in weights.items()}
        final={arm:vector(rows,arm+"_words") for arm in ARMS}
        floor_inputs=np.maximum(raw,0)
        floor0=round_budget(share(floor_inputs*decay),total)
        assert np.sum(floor_inputs)>0
        for arm in ARMS:
            assert np.array_equal(round_budget(adjusted[arm],total),final[arm])
        for ref in REFS:
            p,q=final["probe"],final[ref]
            all_rows.append(dict(id=pid,level=level,category=rows[0]["category"],n_steps=n,reference=ref,total_words=total,
                changed=int(np.any(p!=q)),words_moved=tv(p,q),pre_decay_tv_pp=100*tv(initial["probe"],initial[ref]),
                after_decay_tv_pp=100*tv(adjusted["probe"],adjusted[ref]),final_tv_pp=100*tv(p,q)/total,
                first_delta_words=p[0]-q[0],different_steps=int(np.sum(p!=q)),
                probe_round_max_abs=float(np.max(np.abs(p-adjusted["probe"]*total))),
                ref_round_max_abs=float(np.max(np.abs(q-adjusted[ref]*total))),
                clipped_steps=int(np.sum(raw<.1)),floor_effect_words=tv(floor0,p),
                floor_effect_vector=int(np.any(floor0!=p))))
        for arm in ARMS:
            for i,w in enumerate(final[arm],1):
                step_rows.append(dict(id=pid,arm=arm,level=level,n_steps=n,position=i,words=int(w),share_pp=w/total*100))
    save_csv("budget_by_problem",all_rows)
    save_csv("budget_by_step",step_rows)
    return all_rows,step_rows

def paired_tables(problems,budgets):
    by_id=grouped(problems,"id")
    cost_keys=("solver_completion_tokens","end_tokens","end_latency_seconds")
    each=[]
    for b in budgets:
        idx={r["arm"]:r for r in by_id[b["id"]]}
        p,q=idx["probe"],idx[b["reference"]]
        assert p["status"]==q["status"]=="success"
        each.append(dict(**b,probe_correct=int(p["correct"]),reference_correct=int(q["correct"]),
             **{key:float(p[key])-float(q[key]) for key in cost_keys},
             probe_finish=p["finish_reason"],reference_finish=q["finish_reason"]))
    summary=[]
    for ref in REFS:
        common=[r for r in each if r["reference"]==ref]
        for group,value,rows in [("common","all",common), *[
            (key,val,rs) for key in ("level","category") for val,rs in sorted(grouped(common,key).items())]]:
            n=len(rows)
            rp=np.array([r["probe_correct"] for r in rows])
            rr=np.array([r["reference_correct"] for r in rows])
            delta=rp-rr
            win,loss=int(np.sum(delta==1)),int(np.sum(delta==-1))
            draws=RNG.integers(n,size=(20000,n))
            output=dict(reference=ref,group=group,value=value,n=n,both_correct=int(np.sum((rp==1)&(rr==1))),
                        both_wrong=int(np.sum((rp==0)&(rr==0))),probe_only=win,reference_only=loss,
                        mcnemar_p=float(stats.binomtest(win,win+loss).pvalue) if win+loss else 1.)
            for k,d in [("accuracy_pp",100*delta),*((k,vector(rows,k)) for k in cost_keys)]:
                m,lo,hi=ci(d,draws)
                output.update({k:m,k+"_lo":lo,k+"_hi":hi})
            summary.append(output)
    subgroup=[r for r in summary if r["group"]!="common"]
    ranked=sorted(subgroup,key=lambda r:r["mcnemar_p"])
    adj=0
    for i,r in enumerate(ranked):
        adj=max(adj,min(1.,(len(ranked)-i)*r["mcnemar_p"]))
        r["holm_p_subgroups"]=adj
    save_csv("paired_by_problem",each)
    save_csv("paired_summary",summary)
    return each,summary

def diagnostics(problems,each):
    solver=[]
    for arm in ARMS:
        rows=[r for r in problems if r["arm"]==arm and r["status"]=="success"]
        words=vector(rows,"words")
        generated=vector(rows,"solver_completion_tokens")
        finish=np.array([r["finish_reason"]=="length" for r in rows])
        response=vector(rows,"response_words")
        solver.append(dict(arm=arm,n=len(rows),words_le=int((response<=words).sum()),
            exact_8192=int((generated==8192).sum()),above_8192=int((generated>8192).sum()),
            length=int(finish.sum()),stop=int((~finish).sum()),min_early_tokens=int(generated[~finish].min()),
            length_correct=int(np.sum(finish & (vector(rows,"correct")==1))),
            stop_correct=int(np.sum(~finish & (vector(rows,"correct")==1))),
            pearson=correlation(words,generated,stats.pearsonr),spearman=correlation(words,generated,stats.spearmanr)))
    save_csv("solver_diagnostics",solver)
    sensitive=[]
    for ref,rows in sorted(grouped(each,"reference").items()):
        move=vector(rows,"final_tv_pp")
        signed=vector(rows,"solver_completion_tokens")
        correct=vector(rows,"probe_correct")-vector(rows,"reference_correct")
        for group,rs in [("all",rows),("lower_half",[r for r in rows if r["final_tv_pp"]<=np.median(move)]),
                             ("upper_half",[r for r in rows if r["final_tv_pp"]>np.median(move)])]:
            x=vector(rs,"solver_completion_tokens")
            d=vector(rs,"probe_correct")-vector(rs,"reference_correct")
            sensitive.append(dict(reference=ref,group=group,n=len(rs),
                       median_reallocation_pp=float(np.median(vector(rs,"final_tv_pp"))),
                       mean_abs_token_change=float(np.abs(x).mean()),median_abs_token_change=float(np.median(np.abs(x))),
                       token_change_mean=float(x.mean()),above100=int(np.sum(np.abs(x)>=100)),
                       probe_only=int(np.sum(d==1)),reference_only=int(np.sum(d==-1)),
                       acc_delta_pp=float(d.mean()*100),
                       tv_vs_abs_tokens=correlation(move,np.abs(signed),stats.spearmanr) if group=="all" else None,
                       first_delta_vs_signed_tokens=correlation(vector(rows,"first_delta_words"),signed,stats.spearmanr) if group=="all" else None,
                       tv_vs_correct_delta=correlation(move,correct,stats.spearmanr) if group=="all" else None))
    save_csv("sensitivity",sensitive)
    return solver,sensitive

def figures(steps,budget,each,summary):
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    y=[vector([r for r in steps if int(r["teacher_level"])==i],"probe_raw") for i in range(1,6)]
    axes[0].boxplot(y,showfliers=False)
    axes[0].plot(range(1,6),range(1,6),color="black",ls=":",lw=1)
    axes[0].set(xlabel="Teacher Difficulty",ylabel="Probe raw prediction")
    y=vector(steps,"credit")
    p=vector(steps,"probe_share")
    axes[1].hexbin(y,p,gridsize=28,mincnt=1,cmap="viridis")
    axes[1].plot([0,100],[0,100],color="black",ls=":",lw=1)
    axes[1].set(xlabel="Teacher Credit (points)",ylabel="Normalized Probe share (%)",xlim=(0,100),ylim=(0,100))
    fig.savefig(HERE/"prediction.png",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    refs=[ref.upper() if ref=="pab" else ref.title() for ref in REFS]
    for key,label,color in [("pre_decay_tv_pp","Before decay","#457b9d"),("after_decay_tv_pp","After decay","#2a9d8f"),("final_tv_pp","After rounding","#e9a03b")]:
        values=[np.mean([r[key] for r in budget if r["reference"]==ref]) for ref in REFS]
        axes[0].plot(refs,values,marker="o",label=label,color=color)
    axes[0].set(ylabel="Mean share moved (percentage points)")
    axes[0].legend(frameon=False)
    for ref,lab in zip(REFS,refs,strict=True):
        rs=[r for r in each if r["reference"]==ref]
        axes[1].scatter(vector(rs,"final_tv_pp"),np.abs(vector(rs,"solver_completion_tokens")),s=10,alpha=.3,label=lab)
    axes[1].set(xlabel="Share moved (percentage points)",ylabel="Absolute change in generated tokens")
    axes[1].legend(frameon=False)
    fig.savefig(HERE/"allocation_sensitivity.png",dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.5),layout="constrained")
    rows=[r for r in summary if r["group"]=="common"]
    x=vector(rows,"accuracy_pp")
    ax.errorbar(x,refs,xerr=[x-vector(rows,"accuracy_pp_lo"),vector(rows,"accuracy_pp_hi")-x],fmt="o",color="#305d77")
    ax.axvline(0,color="gray",ls="--")
    ax.set(xlabel="Probe minus reference accuracy (percentage points), 95% paired bootstrap")
    fig.savefig(HERE/"paired_accuracy.png",dpi=160)
    plt.close(fig)

def main():
    problems=load_csv("per_problem")
    steps=load_csv("per_step")
    model=verify(ROOT/"fit/model.json")
    train=read(HERE/"train_predictions.json")
    prediction_tables(dict(train=train,test=steps),model["global_mean"])
    budget,step=budget_tables(steps)
    each,summary=paired_tables(problems,budget)
    diagnostics(problems,each)
    figures(steps,budget,each,summary)

if __name__=="__main__":
    main()
