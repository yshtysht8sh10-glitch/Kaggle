"""評価Cのために、過去の主探索の規模と学習時間を棚卸しする。"""
import pandas as pd
from preflight_nested_cv import DIR, OUT, er, load_json, read

PRIMARY = {
    2:"max_depth_results",3:"cv_summary",4:"leaf_summary",5:"criterion_summary",6:"grid_search_summary",
    7:"feature_engineering_summary",8:"family_binning_summary",9:"randomforest_baseline_summary",
    10:"randomforest_max_depth_summary",11:"randomforest_min_samples_leaf_summary",12:"randomforest_max_features_summary",
    13:"randomforest_n_estimators_summary",14:"randomforest_grid_search_summary",15:"randomforest_unused_features_summary",
    16:"gradientboosting_summary",17:"xgboost_summary",18:"lightgbm_summary",19:"catboost_summary",
}
for first, last, model in [(21,26,"gradientboosting"),(27,32,"xgboost"),(33,39,"lightgbm"),(40,46,"catboost")]:
    PRIMARY.update({n:f"{model}_summary" for n in range(first,last+1)})

RANGES = {
    "DT":"Exp001–008の深さ、min_samples_leaf、criterion、2変数格子、特徴量追加、FamilySizeBinning",
    "RF":"Exp009–015の深さ・葉数制約・分岐候補特徴量数・木数・同時探索・未使用特徴量",
    "GB":"Exp016/021–026の木数×学習率、深さ、葉制約、行抽出、max_features、同時・局所探索",
    "XGB":"Exp017/027–032の木数×学習率、深さ/child weight、抽出、L1/L2、gamma、同時・局所探索",
    "LGB":"Exp018/033–039の木数×学習率、葉/深さ、葉制約、抽出、正則化、gain、同時・局所探索",
    "CB":"Exp019/040–046の木数×学習率、深さ、L2、random_strength、bootstrap、カテゴリ/OHE、同時・局所探索",
}


def family(n):
    if n < 9:return "DT"
    if n < 16:return "RF"
    if 21 <= n <= 26:return "GB"
    if 27 <= n <= 32:return "XGB"
    if 33 <= n <= 39:return "LGB"
    if 40 <= n <= 46:return "CB"
    return {16:"GB",17:"XGB",18:"LGB",19:"CB"}[n]


def run():
    fallback = dict(DT=.004, RF=.18, GB=.12, XGB=.02, LGB=.015, CB=.4)
    rows = [dict(experiment=1, family="DT", conditions=1, fit_seconds_per_search=.004, timing_source="DT近似", file="baseline")]
    for n, suffix in PRIMARY.items():
        filename = f"exp{n:03d}_{suffix}.csv"
        frame = read(filename)
        kind = family(n)
        cols = [c for c in ("mean_fit_seconds","mean_train_time","mean_fit_time") if c in frame]
        measured = frame[cols[0]].dropna() if cols else []
        seconds = sum(measured)+(len(frame)-len(measured))*fallback[kind]
        rows.append(dict(experiment=n,family=kind,conditions=len(frame),fit_seconds_per_search=seconds,
                         timing_source=cols[0] if len(measured)==len(frame) else "候補別記録と代表値、または代表値のみ",file=filename))
    # Exp046の未実行Title付き候補はCの予算から落とさない。
    plan = load_json("exp046_time_plan.json")
    missing = sum(len(x.get("conditions",[])) for x in plan["skipped"])
    rows.append(dict(experiment=46,family="CB",conditions=missing,fit_seconds_per_search=missing*21,
                     timing_source="Exp045ネイティブカテゴリ概算",file="exp046_time_plan.json"))
    detail = pd.DataFrame(rows)
    detail.to_csv(DIR/"C_history_inventory.csv",index=False)
    totals = detail.groupby("family")[["conditions","fit_seconds_per_search"]].sum()
    totals["inner_fits"] = 25*totals.conditions
    totals["fit_seconds"] = 25*totals.fit_seconds_per_search
    totals.to_csv(DIR/"C_family_budget.csv")
    search = sum(load_json("exp051_nested_cv/preflight.json")["search_seconds"].values())
    er.write_json(DIR/"C_plan.json",dict(executed=False,ranges=RANGES,
        per_family=totals.to_dict("index"), inner_fits=int(totals.inner_fits.sum()),
        outer_refit_upper=100, fit_seconds=float(totals.fit_seconds.sum()), integration_seconds=search,
        estimated_seconds=float(totals.fit_seconds.sum())*1.3+search+180,
        design=["各外側Foldで全探索の開始点を共通の事前定義済みベースラインに戻す。",
                "個別ハイパーパラメータと特徴量の各段階を内側だけで比較し、次段の格子をそのFoldの結果から再構築する。",
                "すべての変換を各内側学習集合でfitし、選択された個別構成を同じ内側OOFで統合選択する。",
                "等重み、整数、SLSQPを固定した規則で選択し、選択結果を保存してから外側学習集合でrefitする。",
                "過去の探索規模は見積もり用。履歴から得た勝者・OOF・調整済み前処理は外側Foldに持ち込まない。",
                "Exp020の過去Stackingと補助シード実験は費用集計から除外。今後の実行前に格子・上限・特徴量の扱いを本人とOwnerが確定する。"],
        uncertainty="履歴の探索件数を5×5で展開するシナリオ。候補の重複除外前。動的候補、未計測の学習時間、外側再学習・I/Oの実測により変動。集計時間に30%と180秒の予備を加算。"))


if __name__ == "__main__":
    run()
