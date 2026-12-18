"""既存fit記録から、学習開始前に評価A・Bと計画Cの費用を見積もる。"""
from collections import Counter
from pathlib import Path
import hashlib
import subprocess

from experiment_nested_cv import DIR, FIXED, NAMES, Experiment
from voting_inputs import OUT, er, load_json, read


def run():
    DIR.mkdir(exist_ok=False)
    (DIR/"models").mkdir()
    experiment = Experiment()
    definitions = experiment.definitions
    saved = read("exp016_references_summary.csv").set_index("condition")
    durations = {name: d["metrics"]["mean_fit_seconds"] for name, d in definitions.items() if "metrics" in d}
    durations.update(DT=saved.loc["DT", "mean_fit_seconds"], RF=saved.loc["RF", "mean_fit_seconds"])
    baseline = load_json("exp050_voting_reference_timing.json")["records"]
    for nickname, family in zip(("old_GB","old_XGB","old_LGB","old_CB"),experiment.old["base_models"][1:]):
        values = [x["seconds"] for x in baseline if x["model"] == family]
        durations[nickname] = sum(values)/len(values)
    a = Counter({name:25 for name in set(n for group, _ in FIXED.values() for n in group)})
    inner = Counter({name:25 for name in NAMES})
    # 外側モデルは同一Foldで一度だけfit。選択前の上限は全候補と旧投票の和集合。
    outer = Counter({name:5 for name in durations})
    def estimate(counts):
        return {name:count*durations[name] for name,count in counts.items()}
    counts = dict(A=dict(a), B_inner=dict(inner), B_outer_upper=dict(outer))
    seconds = {label:estimate(c) for label,c in counts.items()}
    search = {}
    for label,n,conditions in (("equal",48,1583),("integer",49,468750),("optimizer",50,60)):
        record=load_json(f"exp{n:03d}_voting_timing.json")
        search[label] = 5*record["seconds"]*conditions/record["conditions"]*(713/4455)
    total=sum(sum(d.values()) for d in seconds.values())+sum(search.values())+90
    # Cは各系列の探索履歴から作る計画用の予算。過去の勝者を候補に限定しない。
    grids=dict(DecisionTree=72,RandomForest=194,GradientBoosting=126,XGBoost=194,LightGBM=272,CatBoost=152)
    costs=dict(DecisionTree=durations["DT"],RandomForest=durations["RF"],
               GradientBoosting=max(durations[n] for n in NAMES if n.startswith("GB")),
               XGBoost=max(durations[n] for n in NAMES if n.startswith("XGB")),
               LightGBM=max(durations[n] for n in NAMES if n.startswith("LGB")),
               CatBoost=durations["CB_D"])
    er.write_json(DIR/"preflight.json",dict(fits=counts, seconds_by_candidate=seconds,
        OOF_seconds_estimate=sum(seconds["A"].values())+sum(seconds["B_inner"].values()),
        search_seconds=search, overhead_seconds=90, total_seconds=total,
        assumption="過去時間を行数で短縮せず使用。探索時間はOOF件数で按分し、整数探索は全6モデルの最大468750条件。",
        C=dict(plan="外側各学習集合でExp001〜046の各系列の探索空間・特徴量レシピを再構成し、内側Foldのみに適用。"
                    "探索履歴由来のパラメータ・特徴量の固定選抜を避け、内側基準で候補を選定して同じ内側OOFで統合も選定。"
                    "仕様と件数を凍結後、外側再fit・評価。以下は計画予算であり、全履歴の完全再現の確定件数ではない。",
               provisional_grid_budget=grids, provisional_inner_fits=25*sum(grids.values()),
               outer_refit_upper=100, conservative_fit_seconds=25*sum(grids[m]*costs[m] for m in grids),
               cost_assumptions=costs, extra_search_seconds=sum(search.values()), executed=False)))
    print("Preflight fit counts", {k:sum(v.values()) for k,v in counts.items()}, "seconds", total, flush=True)
    assert total < 1800, "評価範囲を変更せず、見積もりをOwnerへ報告"


def capture():
    files = [Path(p) for p in subprocess.check_output(["git","ls-files"],text=True).splitlines()]
    files = [f for f in files if f.name not in ["README.md","experiments.csv"]]
    for root in (OUT,er.ROOT/"data",er.ROOT/"submissions"):
        files.extend(p for p in root.rglob("*") if p.is_file() and not p.relative_to(root).parts[0].startswith("exp051"))
    er.write_json(DIR/"protection.json",{str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


if __name__ == "__main__":
    import sys
    capture() if "--capture" in sys.argv else run()
