"""Exp051の再集計・可視化・品質確認と台帳記録。"""
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from experiment_nested_cv import DIR, FIXED, NAMES, InnerEvaluation, digest, split
from voting_inputs import er, aligned, load_json, read

BRANCH = "titanic/stacking/exp051-nested-cv"
BASE = "b591e1e6e70edaf27576e6de689d0c051a9fd5f3"


def git(*args):
    return subprocess.check_output(["git", *args], encoding="utf-8").strip()


def verify(inputs, decisions):
    train, labels, _ = er.data()
    ids = train.PassengerId.to_numpy()
    indices = np.arange(len(train))
    for (kind, method, seed), frame in inputs.groupby(["evaluation","method","seed"]):
        folds = np.zeros(len(train),dtype=int)
        for i,(_,v) in enumerate(split(indices,labels,int(seed)),1):
            folds[v]=i
        aligned(frame.assign(prediction=frame.probability>.5),train,labels,folds)
    for d in decisions:
        stored = d["sha256"]
        assert stored == digest({k:v for k,v in d.items() if k!="sha256"})
        assert not set(d["valid"]) & set(d["train"])
        for inner in d["inner"]:
            assert not set(inner["train"]) & set(inner["valid"])
            assert set(inner["train"]+inner["valid"])==set(d["train"])
        with np.load(DIR/f"inner_{d['outer']}.npz") as data:
            np.testing.assert_array_equal(data["ids"],d["train"])
            for inner in d["inner"]:
                np.testing.assert_array_equal(data["ids"][data["fold"]==inner["fold"]],inner["valid"])
            evaluation = InnerEvaluation(data["probability"], data["actual"], data["fold"])
            for selected in d["selections"].values():
                raw = selected.get("integer_weights")
                measured = evaluation.evaluate(selected["configuration"].split("+"),
                    np.array([json.loads(selected["weights"])]), np.array([json.loads(raw)]) if raw else None).iloc[0]
                np.testing.assert_allclose(measured[["mean_accuracy","log_loss"]].to_numpy(dtype=float),
                    [selected["mean_accuracy"], selected["log_loss"]], atol=1e-14, rtol=1e-14)
        assert all((DIR/"models"/f"B_{d['outer']}_outer_{name}.pkl").stat().st_mtime >=
                   (DIR/f"outer_{d['outer']}_selection.json").stat().st_mtime
                   for name in ["RF","old_CB"])
    prior = {"Exp012":.848465256418304,"Exp020":.8507061703596761}
    prior.update({f"Exp{n:03d}":read(f"exp{n:03d}_voting_results.csv").iloc[0].cv_accuracy for n in (48,49)})
    prior["Exp050"] = read("exp050_voting_results.csv").sort_values("log_loss").iloc[0].cv_accuracy
    for method, value in prior.items():
        data = inputs.query("evaluation == 'A' and seed == 42 and method == @method")
        correct = data.assign(correct=(data.probability>.5)==data.actual)
        np.testing.assert_allclose(correct.groupby("fold").correct.mean().mean(),value,rtol=0,atol=1e-14)
    historical = read("exp050_voting_comparison.csv").set_index("model").mean_accuracy.to_dict()
    historical["Exp050"] = read("exp050_voting_results.csv").sort_values("log_loss").iloc[0].mean_accuracy
    for method in prior:
        data = inputs.query("evaluation == 'A' and seed <= 46 and method == @method")
        score = data.assign(correct=(data.probability>.5)==data.actual).groupby(["seed","fold"]).correct.mean().mean()
        np.testing.assert_allclose(score,historical[method],rtol=0,atol=1e-14)
    # 既存2方式は外側分割で再fitした結果も保存済みOOFと照合する。
    for method in ("Exp012","Exp020"):
        a=inputs.query("evaluation=='A' and seed==42 and method==@method").sort_values("PassengerId")
        b=inputs.query("evaluation=='B' and method==@method").sort_values("PassengerId")
        np.testing.assert_array_equal(a.PassengerId,b.PassengerId)
        np.testing.assert_allclose(a.probability,b.probability,atol=1e-14,rtol=1e-14)


def plot(name, draw):
    fig,ax=plt.subplots(figsize=(11,5))
    draw(ax)
    fig.tight_layout()
    fig.savefig(DIR/f"{name}.png",dpi=130)
    plt.close(fig)


def results():
    inputs = pd.read_csv(DIR/"oof.csv",float_precision="round_trip")
    assert set(inputs.evaluation)=={"A","B"}
    decisions = load_json("exp051_nested_cv/decisions.json")
    verify(inputs,decisions)
    folds = []
    summary = []
    corrections = []
    for (kind,method,seed), frame in inputs.groupby(["evaluation","method","seed"]):
        scores=[]
        for fold,data in frame.groupby("fold"):
            score=er.metrics(data.actual,data.probability)
            scores.append(score["accuracy"])
            folds.append(dict(evaluation=kind,method=method,seed=seed,fold=fold,**score))
        summary.append(dict(evaluation=kind,method=method,seed=seed,cv_accuracy=np.mean(scores),
                            fold_sd=np.std(scores),min_fold=min(scores),max_fold=max(scores),**er.metrics(frame.actual,frame.probability)))
        base=inputs.query("evaluation==@kind and seed==@seed and method=='Exp012'").set_index("PassengerId")
        frame=frame.set_index("PassengerId")
        old=base.loc[frame.index]
        np.testing.assert_array_equal(frame.actual,old.actual)
        np.testing.assert_array_equal(frame.fold,old.fold)
        first=(old.probability>.5)==old.actual
        second=(frame.probability>.5)==frame.actual
        gain=int((~first & second).sum())
        loss=int((first & ~second).sum())
        corrections.append(dict(evaluation=kind,method=method,seed=seed,wrong_to_correct=gain,correct_to_wrong=loss,
            both_correct=int((first & second).sum()),both_wrong=int((~first & ~second).sum()),
            accuracy_difference=(gain-loss)/len(frame),
            logloss_difference=er.metrics(frame.actual,frame.probability)["log_loss"]-er.metrics(old.actual,old.probability)["log_loss"],
            mcnemar_exact_p=binomtest(gain,gain+loss,.5).pvalue if gain+loss else 1.))
    d=pd.DataFrame(folds);s=pd.DataFrame(summary);cor=pd.DataFrame(corrections)
    d.to_csv(DIR/"fold_metrics.csv",index=False)
    s.to_csv(DIR/"seed_metrics.csv",index=False)
    cor.to_csv(DIR/"mcnemar.csv",index=False)
    costs=pd.read_csv(DIR/"cost.csv")
    cost=costs.groupby(["evaluation","method"])[["model_count","trees","bytes","fit_seconds","predict_seconds"]].mean()
    cost.to_csv(DIR/"cost_summary.csv")
    a=s.query("evaluation=='A' and seed>=47").groupby("method").agg(
        new_accuracy=("cv_accuracy","mean"), seed_sd=("cv_accuracy",lambda x: x.std(ddof=0)),
        new_logloss=("log_loss","mean"), min_seed=("cv_accuracy","min"),max_seed=("cv_accuracy","max"))
    b=s.query("evaluation=='B'").set_index("method")
    old=s.query("evaluation=='A' and seed<=46").groupby("method").cv_accuracy.mean()
    fixed42=s.query("evaluation=='A' and seed==42").set_index("method").cv_accuracy
    comparison=a.assign(old_accuracy=old,nested_accuracy=b.cv_accuracy,nested_logloss=b.log_loss,
                        nested_minus_old=b.cv_accuracy-old,fixed_seed42=fixed42,
                        nested_minus_fixed_seed42=b.cv_accuracy-fixed42)
    comparison.to_csv(DIR/"comparison.csv")
    selected=[]
    for decision in decisions:
        outer=decision["outer"]
        for method, choice in decision["selections"].items():
            names=choice["configuration"].split("+")
            weights=json.loads(choice["weights"])
            score=d.query("evaluation=='B' and method==@method and fold==@outer").iloc[0]
            selected.append(dict(fold=outer,method=method,configuration=choice["configuration"],weights=choice["weights"],
                                 integer_weights=choice.get("integer_weights",""), converged=choice.get("converged"),
                                 inner_accuracy=choice["mean_accuracy"],outer_accuracy=score.accuracy,
                                 accuracy_gap=choice["mean_accuracy"]-score.accuracy,inner_logloss=choice["log_loss"],
                                 outer_logloss=score.log_loss,logloss_gap=score.log_loss-choice["log_loss"],
                                 matches_exp049=tuple(n for n,w in zip(names,weights) if w>0)==FIXED["Exp049"][0]))
    selection=pd.DataFrame(selected)
    selection.to_csv(DIR/"selection_summary.csv",index=False)
    weight_rows=[]
    for row in selection.itertuples():
        weights=dict(zip(row.configuration.split("+"),json.loads(row.weights)))
        for name in NAMES:
            weight_rows.append(dict(method=row.method,fold=row.fold,candidate=name,family=name.split("_")[0],
                                    weight=weights.get(name,0),used=weights.get(name,0)>0,
                                    explicit_zero=name in weights and weights[name]==0))
    w=pd.DataFrame(weight_rows)
    for column in ("candidate","family"):
        grouped=w.groupby(["method","fold",column])[["weight","used","explicit_zero"]].sum()
        aggregate=grouped.groupby(["method",column]).agg(adoptions=("used","sum"),average_weight=("weight","mean"),
             weight_sd=("weight",lambda x: x.std(ddof=0)),explicit_zeros=("explicit_zero","sum"))
        aggregate.to_csv(DIR/f"{column}_frequency.csv")
    def frame_plot(name,frame,ylabel):
        plot(name,lambda ax:(frame.plot(ax=ax,kind="bar",rot=0),ax.set_ylabel(ylabel)))
    frame_plot("01_cv_comparison",comparison[["old_accuracy","new_accuracy","nested_accuracy"]],"CV Accuracy")
    frame_plot("02_additional_seeds",s.query("evaluation=='A' and seed>=47").pivot(index="seed",columns="method",values="cv_accuracy"),"CV Accuracy")
    frame_plot("03_outer_folds",d.query("evaluation=='B'").pivot(index="fold",columns="method",values="accuracy"),"Accuracy")
    frame_plot("04_inner_outer_gap",selection.pivot(index="fold",columns="method",values="accuracy_gap"),"Inner minus outer Accuracy")
    def heatmap(ax,frame,title):
        image=ax.imshow(frame,aspect="auto")
        ax.set(xticks=range(len(frame.columns)),xticklabels=frame.columns,yticks=range(len(frame)),yticklabels=frame.index,title=title)
        ax.tick_params(axis="x",rotation=45)
        ax.figure.colorbar(image,ax=ax)
    pivot=w.pivot(index=["method","fold"],columns="candidate",values="weight")
    plot("05_outer_configurations",lambda ax:heatmap(ax,(pivot>0).astype(int),"Selected candidates"))
    plot("06_outer_weights",lambda ax:heatmap(ax,pivot,"Normalized weights"))
    freq=w.groupby(["method","family"]).used.sum().unstack()
    frame_plot("07_adoption_frequency",freq,"Outer folds selected")
    def scatter(ax,x,y,table,xlabel):
        ax.scatter(table[x],table[y])
        for method,row in table.iterrows():
            ax.annotate(method,(row[x],row[y]),xytext=(5,5),textcoords="offset points")
        ax.set(xlabel=xlabel,ylabel="Nested CV Accuracy")
    plot("08_accuracy_logloss",lambda ax:scatter(ax,"log_loss","cv_accuracy",b,"OOF LogLoss"))
    plot("09_accuracy_complexity",lambda ax:scatter(ax,"trees","cv_accuracy",b.join(cost.loc["B"]),"Mean trees / fold"))
    nested_cor=cor.query("evaluation=='B'").set_index("method")
    frame_plot("10_error_changes",nested_cor[["wrong_to_correct","correct_to_wrong"]],"Passengers vs Exp012")
    return comparison,b,selection,nested_cor,cost


def report():
    comparison,b,selection,cor,cost=results()
    a=comparison.sort_values("new_accuracy",ascending=False)
    # 固定候補から、基準・追加分割精度首位・追加分割LogLoss首位を最大3つ残す。
    shortlist=list(dict.fromkeys(["Exp012",a.index[0],a.new_logloss.idxmin()]))
    definitions=load_json("exp051_nested_cv/candidate_definitions.json")
    candidates={}
    for name in shortlist:
        names,weights=FIXED[name]
        candidates[name]=dict(weights=dict(zip(names,weights)),
                              parameters={m:definitions[m].get("parameters",definitions[m].get("specified_by_fold",{})) for m in names},
                              features=list(er.BASE),
                              feature_variants={m:definitions[m].get("config",{}).get("variant","A") for m in names},
                              new_accuracy=float(a.loc[name,"new_accuracy"]),new_logloss=float(a.loc[name,"new_logloss"]),
                              rationale=("現行基準、単一モデルで運用コストの基準" if name=="Exp012" else
                                         "固定候補の追加5分割でAccuracyまたはLogLoss首位。Bは方式の評価なので固定候補の点数に転用しない"))
    er.write_json(DIR/"shortlist.json",candidates)
    history=load_json("exp051_nested_cv/protection.json")
    for p,checksum in history.items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==checksum,p
    timing=load_json("exp051_nested_cv/timing.json")
    decisions=load_json("exp051_nested_cv/decisions.json")
    search=pd.DataFrame([dict(outer=d["outer"],**d["elapsed"]) for d in decisions])
    search.to_csv(DIR/"search_timing.csv",index=False)
    fit_log=pd.read_csv(DIR/"fits.csv")
    phase=np.where(fit_log.context.str.startswith("A_"), "A_extra_seeds",
                   np.where(fit_log.context.str.contains("_inner_"), "B_inner", "B_outer"))
    fit_counts=fit_log.assign(phase=phase).groupby(["phase","family"]).agg(
        fits=("context","size"), fit_seconds=("fit_seconds","sum"), predict_seconds=("predict_seconds","sum"))
    assert not fit_log.duplicated(["context","candidate"]).any()
    assert (phase=="A_extra_seeds").sum()==300 and (phase=="B_inner").sum()==400
    text=["Exp051 評価A・B完了。評価Cは計画のみ。",
          comparison.to_string(), b[["cv_accuracy","fold_sd","log_loss","roc_auc","precision","recall","f1","tn","fp","fn","tp"]].to_string(),
          selection.to_string(index=False),cor.to_string(),cost.to_string(),
          "Aの追加seed精度\n"+pd.read_csv(DIR/"seed_metrics.csv").query("evaluation=='A'").pivot(index="seed",columns="method",values="cv_accuracy").to_string(),
          "Bの候補採用頻度と重み\n"+pd.read_csv(DIR/"candidate_frequency.csv").query("adoptions>0 or explicit_zeros>0").to_string(index=False),
          "Bのモデル種類別採用頻度と重み\n"+pd.read_csv(DIR/"family_frequency.csv").to_string(index=False),
          "Exp049固定構成と有効候補が一致した外側Fold数（重みは不問）\n"+selection.groupby("method").matches_exp049.sum().to_string(),
          "fit数\n"+fit_counts.to_string()+"\n実測 "+json.dumps(timing,ensure_ascii=False),
          "内側探索の工程別実測（各Foldで等重み1583構成・SLSQP 60回）\n"+search.to_string(index=False),
          "事前見積もり "+json.dumps({k:v for k,v in load_json("exp051_nested_cv/preflight.json").items() if k!="C"},ensure_ascii=False),
          "評価C "+json.dumps(load_json("exp051_nested_cv/C_plan.json"),ensure_ascii=False),
          "固定候補の引き継ぎ "+json.dumps(er.clean(candidates),ensure_ascii=False),
          "Aは既存891件で選ばれた固定候補の再評価。Bは統合選択を各外側学習集合に隔離した方式の比較。"
          "Bの16候補は同じ891件を使った過去の探索で選ばれたため、個別候補の選択バイアスが残る。McNemarは探索的参考値。"
          "Cは範囲と費用の承認待ち。Exp052への引き継ぎは固定候補の比較表・Nested CVのFold別選択・残存バイアス・費用計画。"
          "採用判断は本人とOwner。費用表はAの新規seedおよびBの外側refitの平均で、過去再利用モデルの費用は含めない。"
          "モデルサイズはpickle protocol 5モデル単体の合算値。候補採用頻度、平均重み・SDには不採用Foldの0を含む。",
          f"品質：統合・提出・Nested CVの単体10件と共通回帰6件、Exp012/020/048/049/050 seed42と5シード平均再現、固定基準2方式の外側再fit一致、"
          f"内外分割と選択保存順、既存{len(history)}ファイルのSHA256を確認。"]
    (DIR/"owner_report.txt").write_text("\n\n".join(text),encoding="utf-8")
    return comparison


def record():
    result=pd.read_csv(DIR/"comparison.csv").set_index("method")
    sha=git("rev-parse","HEAD")
    path=er.ROOT/"experiments.csv"
    with path.open(encoding="utf-8",newline="") as file:
        previous=list(csv.DictReader(file))
    base=list(csv.DictReader(io.StringIO(git("show",f"{BASE}:001_Titanic/experiments.csv"))))
    assert base==previous
    row=dict.fromkeys(previous[0],"")
    row.update(experiment_id="Exp051",date="2026-12-18",experiment_name="Fixed and nested soft voting evaluation",
               model="RandomForest and Soft Voting",parent_experiment="Exp050",status="completed",git_commit=sha,
               features="各既存候補のFold内特徴量を継承",parameters="A:固定5候補、B:16既存候補で統合選択を入れ子化、C:計画のみ",
               notes="A・B完了。評価Cは計画のみ。Nested CV: " + ", ".join(f"{k}={v:.8f}" for k,v in result.nested_accuracy.items()))
    with path.open("a",encoding="utf-8",newline="") as file:
        csv.DictWriter(file,fieldnames=list(row),lineterminator="\n").writerow(row)
    with (er.ROOT/"README.md").open("a",encoding="utf-8") as file:
        file.write("\n\n## Exp051 固定候補の再評価とNested CV\n\n"
                   "評価Aは固定構成をseed47〜51で確認。Bは内側の構成・重み選択後に外側で採点。"
                   "既存16候補の選択には全891件を使用済みであるため、Bにも候補選択由来のバイアスが残る。"
                   "評価Cは個別探索を含む計画と費用見積もりのみ。\n\n"
                   "追加5分割の固定候補ではExp020がAccuracy首位、Exp050がLogLoss最小。"
                   "外側評価ではExp020がAccuracy首位、整数重みの選択方式がLogLoss最小で、"
                   "同方式のAccuracyは単体のExp012と同率だった。"
                   "最終候補はExp012（単体の現行基準）、Exp020（固定候補のAccuracy）、"
                   "Exp050（固定候補のLogLoss）。固定3候補の選定も同じ891件に基づく。\n\n"
                   "```text\n"+"\n".join(line.rstrip() for line in result.to_string().splitlines())+"\n```\n\n"
                   f"実装SHA `{sha}`。成果物は `analysis/exp051_nested_cv/`。"
                   "既存環境で `preflight_nested_cv.py`、`experiment_nested_cv.py`、`plan_nested_cv.py`、"
                   "`report_nested_cv.py` を `models/Stacking` 配下から実行する。\n")


if __name__ == "__main__":
    record() if "--record" in sys.argv else report()
