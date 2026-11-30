"""Read sealed F3 journals and write reproducible CPU-only tables and figures."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
ROOT = REPO / "experiments/linear_probe/runs/difficulty_f3_recovery/c5dff43e75e3d7f4e181dd4f400cbfc1c40ed4a417cc87e72b95bfb47a100766"
ARMS = ("vanilla", "pab", "probe", "uniform", "position")
PHASES = ("capture", "teacher", "predict", *ARMS)
DEPS = dict(vanilla=(), pab=("capture", "teacher"), probe=("capture", "predict"),
            uniform=("capture",), position=("capture",))
BUDGET = (200, 250, 350, 450, 600)
KEYS = ("prompt_tokens", "completion_tokens", "latency_seconds")

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def verify(path):
    record = read(path)
    assert digest({k:v for k,v in record.items() if k != "fingerprint"}) == record["fingerprint"], path
    return record

def journal(row, phase):
    path = ROOT / "training" / digest(row["id"]) / f"{phase}.json"
    record = verify(path)
    assert (record["id"], record["phase"], record["manifest"]) == (row["id"], phase, ROOT.name)
    return record

def csv_out(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def cost(record):
    attempts = record.get("attempts", [])
    infra = record.get("infrastructure_attempts", [])
    rejected = [a for i,a in enumerate(attempts)
                if record["status"] != "success" or i != len(attempts)-1 or "reason" in a]
    result = dict(attempts=len(attempts)+len(infra), failed_attempts=len(rejected)+len(infra))
    for name, values in (("", attempts+infra), ("failed_", rejected+infra)):
        for key in KEYS:
            usages = [a.get("usage", {}).get(key) for a in values]
            result[name+key] = sum(v for v in usages if v is not None)
            result[name+key+"_missing"] = sum(v is None for v in usages)
    return result

def total(row, *stages, key):
    return sum(row[f"{phase}_{key}"] for phase in stages)

def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))

def accuracy(rows):
    return mean(rows,"correct") * 100

def correlation(x, y, func):
    return float(func(x,y).statistic) if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else None

def regression(x,y):
    x,y = np.array(x),np.array(y)
    error = y-x
    return dict(n=len(x), target_mean=float(x.mean()), prediction_mean=float(y.mean()),
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                r2=float(1-(error**2).sum()/((x-x.mean())**2).sum()) if np.ptp(x)>0 else None,
                pearson=correlation(x,y,stats.pearsonr), spearman=correlation(x,y,stats.spearmanr))

def allocate(values, words):
    mixed = np.array(values)*np.arange(len(values),0,-1,dtype=float)**2
    mixed /= mixed.sum()
    vector = np.floor(mixed*words).astype(int)
    vector[np.argsort(-mixed)[:words-vector.sum()]] += 1
    return vector.tolist()

def main():
    doc = verify(ROOT/"manifest.json")
    analysis_path, = ROOT.glob("analysis-*.json")
    analysis = verify(analysis_path)
    model = verify(ROOT/"fit/model.json")
    approval = verify(ROOT/"production-approval.json")
    weights = ROOT/"fit"/model["weights"]
    assert sha(weights) == model["weights_sha256"]
    parent = ROOT.parents[1]/"difficulty_f3_main"/doc["recovery"]["source"]/"manifest.json"
    assert sha(parent) == doc["recovery"]["manifest_sha256"]
    for path, checksum in doc["code"].items():
        assert sha(REPO/path) == checksum, path

    metadata = {str(row["dataset_index"]):row for row in read(OUT/"math500_types.json")}
    test = {row["id"]: row for row in doc["test"]}
    train = {row["id"]: row for row in doc["train"]}
    assert len(test)==500 and len(train)==2000 and not test.keys() & train.keys()
    assert len({row["problem_hash"] for row in [*test.values(), *train.values()]}) == 2500
    by_phase = {phase:Counter() for phase in PHASES}
    stored = {(r["id"],r["arm"]):r for r in analysis["records"]}
    assert len(stored)==len(analysis["records"])==2500
    expected = {(digest(r),p) for r in test for p in PHASES}
    expected |= {(digest(r),p) for r in train for p in ("capture","teacher")}
    observed = {(p.parent.name,p.stem) for p in (ROOT/"training").glob("*/*.json") if p.stem in PHASES}
    assert expected == observed, (expected-observed,observed-expected)
    tasks = read(ROOT/"submission.json")["tasks"]
    sessions = [read(p) for p in (ROOT/"sessions").glob("*.json")]
    account = {r[0]:r[1:] for r in csv.reader((OUT/"slurm_accounting.tsv").open(), delimiter="|")}
    assert len(tasks)==len(sessions)==152
    for task in tasks.values():
        job = task["job"]
        assert account[job][:2] == ["COMPLETED","0:0"]
        receipt, = [s for s in sessions if s["job"]==job]
        assert receipt["manifest"] == ROOT.name and receipt["completed"]
    solver_sessions = [s for s in sessions if s["phase"] in
                       ("test-vanilla", "test-pab", "test-probe", "test-controls")]
    assert len(solver_sessions) == 40
    for receipt in solver_sessions:
        argv = read(ROOT/"jobs"/receipt["job"]/"server.json")["argv"]
        flags = {"--model": doc["plan"]["solver"]["path"],
                 "--served-model-name": doc["plan"]["solver"]["model"],
                 "--tensor-parallel-size": doc["solver"]["tp"],
                 "--dtype": doc["solver"]["dtype"],
                 "--max-model-len": doc["solver"]["context"],
                 "--max-num-seqs": approval["concurrency"], "--seed": doc["solver"]["seed"]}
        assert all(argv[argv.index(key)+1] == str(value) for key,value in flags.items())
    omitted, = {s["job"] for s in sessions} - {s["job"] for s in analysis["sessions"]}
    assert omitted == tasks["analyze"]["job"]
    recovery = {p:Counter() for p in ("predict","probe")}
    recovery_started = min(s["started_at"] for s in sessions if s["job"] in ("225191","225192"))
    existing_before_recovery = 0
    failures = []
    per_problem, per_step = [], []
    for pid,row in test.items():
        rec = {phase:journal(row,phase) for phase in PHASES}
        cap,teacher,pred = (rec[p] for p in PHASES[:3])
        cat = metadata[pid]["subject"]
        assert metadata[pid]["problem_hash"] == digest(row["query"])
        assert metadata[pid]["level"] == row["level"]
        for phase,value in rec.items():
            by_phase[phase][value["status"]] += 1
            if phase in recovery and value["job"] in ("225191","225192"):
                assert row["chunk"] == 1
                recovery[phase][value["status"]] += 1
            else:
                assert value["ended_at"] < recovery_started
                existing_before_recovery += 1
        if cap["status"] != "success":
            failures.append(dict(id=pid,level=row["level"],category=cat,reason=cap["reason"],chunk=row["chunk"]))
        for value in (teacher,pred):
            assert value["parent"] == cap["fingerprint"]
        if pred["status"]=="success":
            assert pred["weights_sha256"]==model["weights_sha256"]
            n = len(cap["steps"])
            for i,(level,credit,raw,clipped) in enumerate(zip(teacher["levels"],teacher["credits"],pred["raw"],pred["difficulty"],strict=True)):
                per_step.append(dict(id=pid,level=row["level"],category=cat,n_steps=n,position=i+1,
                                     teacher_level=level,credit=credit,probe_raw=raw,
                                     probe_clipped=clipped,probe_share=100*clipped/sum(pred["difficulty"]),
                                     position_level=model["position"][f"{n}:{i}"],uniform_share=100/n,
                                     **{f"{a}_words":rec[a]["words"][i] for a in ARMS[1:]}))
        for arm in ARMS:
            value = rec[arm]
            official = stored[(pid,arm)]
            assert value["status"]==official["status"] and bool(value.get("correct"))==official["correct"]
            assert value.get("score")==official["score"]
            for phase,parent_hash in value.get("parents",{}).items():
                assert parent_hash==rec[phase]["fingerprint"]
            words = value.get("words",[])
            if value["status"]=="success":
                config = {k:value["request"][k] for k in ("model","max_tokens","temperature","top_p","seed")}
                assert config == {**{k:doc["solver"][k] for k in config if k!="model"},"model":doc["plan"]["solver"]["model"]}
                capture_steps = ()
                if arm!="vanilla":
                    capture_steps = cap["steps"]
                    n = len(cap["steps"])
                    budget_weights = dict(pab=teacher["credits"], probe=pred["difficulty"],
                                          uniform=[1]*n,position=[model["position"][f"{n}:{i}"] for i in range(n)])
                    assert words == allocate(budget_weights[arm],BUDGET[row["level"]-1])
                templates = doc["solver_templates"]
                decomposed = "\n\n".join(
                    f"{step} Please only think a little, and directly solve it using up to {word} words."
                    for step,word in zip(capture_steps,words,strict=True))
                fields = dict(query=row["query"],question=row["query"],reference=row.get("reference") or "None.",
                              level=row["level"],decomposed=decomposed,
                              instruction=templates["math"]["_instruction_prompt"],
                              output_format=templates["math"]["_output_format"])
                template = templates["vanilla" if arm=="vanilla" else "planned"]
                assert value["request"]["messages"] == [
                    dict(role=role,content=template[role].format(**fields)) for role in ("system","user")]
            item = dict(id=pid,level=row["level"],category=cat,chunk=row["chunk"],arm=arm,job=value["job"],
                        status=value["status"],correct=int(bool(value.get("correct"))),
                        reason=value.get("reason"), finish_reason=value.get("finish_reason"),
                        words=sum(words),word_vector=json.dumps(words),
                        journal_span_seconds=official["span_seconds_including_gaps"],
                        probe_seconds=pred.get("seconds",0) if arm=="probe" else 0)
            for stage in ("capture","teacher","solver"):
                source = value if stage=="solver" else rec[stage] if stage in DEPS[arm] else {}
                item.update({f"{stage}_{k}":v for k,v in cost(source).items()})
            for key in KEYS:
                item["planner_"+key] = total(item,"capture","teacher",key=key)
                item["end_"+key] = total(item,"capture","teacher","solver",key=key)
            item["end_latency_seconds"] += item["probe_seconds"]
            item["end_tokens"] = item["end_prompt_tokens"] + item["end_completion_tokens"]
            response = value.get("api_stage",{}).get("result") or {}
            item["response_words"] = sum(len((response.get(k) or "").split()) for k in ("content","reasoning_content")) if response else None
            per_problem.append(item)

    assert all(sum(c.values())==500 for c in by_phase.values())
    assert all(sum(c.values())==50 for c in recovery.values())
    for phase in PHASES[:3]:
        assert by_phase[phase] == analysis["stage_counts"][phase]
    for arm in ARMS:
        own = [r for r in per_problem if r["arm"]==arm]
        for stage in ("capture","teacher","solver"):
            for key in KEYS:
                metric = analysis["arms"][arm]["attributed_cost"][stage][key]
                assert abs(sum(r[stage+"_"+key] for r in own)-metric["known_sum"])<1e-5
                assert sum(r[stage+"_"+key+"_missing"] for r in own)==metric["missing_attempts"]

    train_counts = Counter()
    labels = []
    source = {r["id"]:r for r in model["source"]}
    archive_checks = 0
    # Hash recorded feature archives as well as their journal references.
    for pid,row in {**train,**test}.items():
        c,t = (journal(row,phase) for phase in ("capture","teacher"))
        if c["status"]=="success":
            assert sha(ROOT/"training"/digest(pid)/c["archive"])==c["archive_sha256"]
            archive_checks += 1
        if pid in train:
            train_counts[f"capture:{c['status']}"] += 1
            train_counts[f"teacher:{t['status']}"] += 1
            if pid in source:
                assert source[pid] == dict(id=pid,capture=c["fingerprint"],teacher=t["fingerprint"],archive_sha256=c["archive_sha256"])
                labels.extend(t["levels"])
    assert len(labels) == model["n_steps"]
    accepted = {train[pid]["original_id"] for pid in source}
    outer_seen = set()
    for fold in [*model["outer"],model["configuration"]]:
        tr,te,a,b = map(set,(fold["train"],fold["test"],fold["inner_train"],fold["inner_validation"]))
        assert not (tr & te or a & b or te & outer_seen)
        assert tr|te==accepted and a|b==tr
        outer_seen |= te
    assert outer_seen==accepted

    handoff=verify(OUT.parent/"8b-handoff-c552742.json")
    common=accepted & set(handoff["accepted"])
    historical_folds=[]
    seen=set()
    for old,new in zip(handoff["outer"],model["outer"],strict=True):
        old_tr,old_te,old_a,old_b = [common & set(v) for v in
            (old["train"],old["test"],old["inner"]["seed0"]["train"],old["inner"]["seed0"]["val"])]
        assert old_tr | old_te == common and not old_tr & old_te and not seen & old_te
        assert old_a | old_b == old_tr and not old_a & old_b
        seen |= old_te
        new_te = common & set(new["test"])
        historical_folds.append(dict(projected_8b_holdout=len(old_te),production_70b_holdout=len(new_te),
                                     same_ids=len(old_te & new_te),identical=old_te==new_te))
    assert seen == common
    integrity=dict(analysis=analysis_path.name,analysis_sha256=sha(analysis_path),weights_sha256=sha(weights),
                   manifest_sha256=sha(ROOT/"manifest.json"),analysis_sessions=len(analysis["sessions"]),
                   ledger_sessions=len(sessions),analysis_omitted_session=omitted,stages=by_phase,
                   matching_solver_runtime_receipts=len(solver_sessions),
                   predating_recovery_evaluation_journals=existing_before_recovery,
                   recovery=recovery,capture_failures=failures,train_counts=train_counts,
                   archives_verified=archive_checks,fit_layers=doc["layers"],fit_alphas=doc["alphas"],
                   fit_outer=[{k:len(v) if isinstance(v,list) else v for k,v in fold.items()} for fold in model["outer"]],
                   training_labels=Counter(labels),oof_rmse=float(np.sqrt((1-model["metrics"]["r2"])*np.var(labels))),
                   historical_common=len(common),historical_folds=historical_folds,
                   historical_8b_only=len(set(handoff["accepted"])-accepted),
                   new_70b_only=len(accepted-set(handoff["accepted"])),concurrency=approval["concurrency"],
                   near_match_in_fit=doc["near_matches"][0]["train_id"] in source)

    common_ids = set(test)-{r["id"] for r in per_problem if r["status"]!="success"}
    summary,groups,paired,allocation,probe = [],[],[],[],[]
    rng = np.random.default_rng(20261130)
    for cohort,ids in (("all",set(test)),("common",common_ids)):
        arms={arm:[r for r in per_problem if r["arm"]==arm and r["id"] in ids] for arm in ARMS}
        for arm, rows in arms.items():
            summary.append(dict(cohort=cohort,arm=arm,n=len(rows),accuracy=accuracy(rows),
                correct=sum(r["correct"] for r in rows),wrong=sum(not r["correct"] and r["status"]=="success" for r in rows),
                blocked=sum(r["status"]=="blocked" for r in rows),failed=sum(r["status"]=="final_failure" for r in rows),
                **{k:mean(rows,k) for k in rows[0] if k.endswith(("tokens","seconds","attempts"))
                   and k not in ("journal_span_seconds",)},
                **{f"span_n":sum(r["journal_span_seconds"] is not None and r["status"]=="success" for r in rows),
                   "span_mean":mean([r for r in rows if r["journal_span_seconds"] is not None and r["status"]=="success"],"journal_span_seconds")},
                **{f"save_{ref}_{label}":100*(1-mean(rows,key)/mean(arms[ref],key))
                   for ref in ("vanilla","pab") for label,key in (("total","end_tokens"),("generated","end_completion_tokens"),("seconds","end_latency_seconds"))}))
            for field in ("level","category"):
                for group in sorted({r[field] for r in rows}):
                    selected=[r for r in rows if r[field]==group]
                    groups.append(dict(cohort=cohort,group=field,value=group,arm=arm,n=len(selected),
                                       correct=sum(r["correct"] for r in selected),accuracy=accuracy(selected),
                                       blocked=sum(r["status"]=="blocked" for r in selected),
                                       solver_generated=mean(selected,"solver_completion_tokens"),
                                       end_tokens=mean(selected,"end_tokens"),end_seconds=mean(selected,"end_latency_seconds")))
        draws=rng.integers(len(ids),size=(20000,len(ids)))
        for i,a in enumerate(ARMS):
            for b in ARMS[:i]:
                x,y=arms[a],arms[b]
                assert [r["id"] for r in x]==[r["id"] for r in y]
                d=np.array([r["correct"]-s["correct"] for r,s in zip(x,y,strict=True)])
                win,loss=int(np.sum(d>0)),int(np.sum(d<0))
                row=dict(cohort=cohort,arm=a,reference=b,n=len(d),wins=win,losses=loss,
                         both_correct=sum(r["correct"] and s["correct"] for r,s in zip(x,y,strict=True)),
                         both_noncorrect=sum(not r["correct"] and not s["correct"] for r,s in zip(x,y,strict=True)),
                         mcnemar_p=stats.binomtest(win,win+loss).pvalue if win+loss else 1.0)
                for label,delta in [("accuracy_pp",100*d), *[(k,np.array([r[k]-s[k] for r,s in zip(x,y,strict=True)]))
                                        for k in ("solver_completion_tokens","end_tokens","end_latency_seconds")]]:
                    lo,hi=np.percentile(np.mean(delta[draws],axis=1),[2.5,97.5])
                    row.update({label:float(delta.mean()),label+"_lo":float(lo),label+"_hi":float(hi)})
                paired.append(row)

    steps_by_id = {pid:[r for r in per_step if r["id"]==pid] for pid in common_ids}
    for step in per_step:
        step["position_share"] = 100*step["position_level"]/sum(
            r["position_level"] for r in steps_by_id[step["id"]])
    for subset,groupset in [("all",["all"]),("level",range(1,6)),("n_steps",range(2,6)),
                             ("position",range(1,6)),("n_steps:position",[(n,i) for n in range(2,6) for i in range(1,n+1)])]:
        for group in groupset:
            rs=[r for r in per_step if subset=="all" or (r["n_steps"],r["position"])==group or r.get(subset)==group]
            target=[r["teacher_level"] for r in rs]
            for pred_key in ("probe_raw","probe_clipped","position_level"):
                probe.append(dict(group=subset,value=str(group),comparison="teacher_level",predictor=pred_key,
                                  problems=len({r["id"] for r in rs}),**regression(target,[r[pred_key] for r in rs])))
            for pred_key in ("probe_share","uniform_share","position_share"):
                probe.append(dict(group=subset,value=str(group),comparison="teacher_credit",predictor=pred_key,
                                  problems=len({r["id"] for r in rs}),
                                  **regression([100*r["credit"]/sum(t["credit"] for t in steps_by_id[r["id"]]) for r in rs],
                                               [r[pred_key] for r in rs])))

    for arm in ARMS[1:]:
        x=[r for r in per_problem if r["arm"]==arm and r["id"] in common_ids]
        words=[r["words"] for r in x]
        toks=[r["solver_completion_tokens"] for r in x]
        allocation.append(dict(arm=arm,n=len(x),sum_mismatch=sum(r["words"]!=BUDGET[r["level"]-1] for r in x),
            exceeds_8192=sum(t>8192 for t in toks),finish_length=sum(r["finish_reason"]=="length" for r in x),
            pearson=correlation(words,toks,stats.pearsonr),spearman=correlation(words,toks,stats.spearmanr),
            whole_response_words_over_budget=sum(r["response_words"]>r["words"] for r in x),
            probe_diff_vector=sum(p["word_vector"]!=r["word_vector"] for p,r in
                zip([r for r in per_problem if r["arm"]=="probe" and r["id"] in common_ids],x,strict=True)),
            probe_step_mean_abs_words=float(np.mean([abs(s[arm+"_words"]-s["probe_words"]) for s in per_step])),
            first_step_share=float(np.mean([s[arm+"_words"]/BUDGET[s["level"]-1] for s in per_step if s["position"]==1]))))
    for name,rows in (("per_problem",per_problem),("per_step",per_step),("performance",summary),
                      ("subgroups",groups),("paired",paired),("allocation",allocation),("probe_metrics",probe)):
        csv_out(name+".csv",rows)
    (OUT/"integrity.json").write_text(json.dumps(integrity,ensure_ascii=False,indent=2)+"\n")
    figures(summary,groups,per_step,per_problem,common_ids)

def figures(summary,groups,steps,rows,common_ids):
    common=[r for r in summary if r["cohort"]=="common"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    for ax,suffix,label in zip(axes,("completion_tokens","latency_seconds"),("Generated tokens / problem","Recorded service seconds / problem")):
        base=np.zeros(len(ARMS))
        for stage,color in zip(("capture","teacher","solver"),("#457b9d","#e9a03b","#2a9d8f")):
            values=[r[stage+"_"+suffix] for r in common]
            ax.bar([a.upper() if a=="pab" else a.title() for a in ARMS],
                   values,bottom=base,label=stage.title(),color=color)
            base+=values
        ax.set_ylabel(label)
        ax.tick_params(axis="x",labelrotation=20)
    axes[0].legend(frameon=False)
    fig.savefig(OUT/"cost.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    for arm in ARMS:
        r=next(r for r in common if r["arm"]==arm)
        axes[0].scatter(r["end_tokens"],r["accuracy"],label=arm.upper() if arm=="pab" else arm.title())
        g=[r for r in groups if r["cohort"]=="all" and r["group"]=="level" and r["arm"]==arm]
        axes[1].plot([r["value"] for r in g],[r["accuracy"] for r in g],marker="o",
                     label=arm.upper() if arm=="pab" else arm.title())
    axes[0].set(xlabel="Input + generated tokens (common N=496)",ylabel="Accuracy (%)")
    axes[1].set(xlabel="MATH level (all N=500)",ylabel="Accuracy (%)",xticks=range(1,6))
    axes[1].legend(frameon=False)
    fig.savefig(OUT/"accuracy.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    for target in range(1,6):
        vals=[s["probe_raw"] for s in steps if s["teacher_level"]==target]
        axes[0].boxplot(vals,positions=[target],widths=.55,showfliers=False)
    axes[0].set(xlabel="Teacher Difficulty",ylabel="Raw F3 prediction",xticks=range(1,6))
    for arm in ARMS[1:]:
        subset=[r for r in rows if r["arm"]==arm and r["id"] in common_ids]
        x=sorted({r["words"] for r in subset})
        axes[1].plot(x,[mean([r for r in subset if r["words"]==w],"solver_completion_tokens") for w in x],
                     marker="o",label=arm.upper() if arm=="pab" else arm.title())
    axes[1].set(xlabel="Total prompted word budget",ylabel="Mean Solver output tokens")
    axes[1].legend(frameon=False)
    fig.savefig(OUT/"probe_budget.png",dpi=155)
    plt.close(fig)

if __name__=="__main__":
    main()
