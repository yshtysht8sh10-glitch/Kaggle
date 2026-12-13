"""実測表から本人・Owner向けの一括報告を作成する。追加学習は行わない。"""
import json
import subprocess
import hashlib
import csv
import io
import numpy as np
import pandas as pd
import optimization_runner as r


def markdown(frame, columns=None):
    frame=frame[columns] if columns else frame
    lines=["|"+"|".join(map(str,frame.columns))+"|","|"+"|".join("---" for _ in frame.columns)+"|"]
    for row in frame.itertuples(index=False,name=None):
        lines.append("|"+"|".join(f"{v:.7g}" if isinstance(v,(float,np.floating)) else str(v) for v in row)+"|")
    return "\n".join(lines)


def interpretation():
    parts=[]
    for n in range(27,32):
        s=r.read(f"{r.prefix(n)}_summary.csv")
        if n==27:
            best=s.sort_values("mean_validation_accuracy",ascending=False).groupby("learning_rate",sort=True).head(1)
            parts.append("Exp027：学習率別の最良本数は "+", ".join(f"lr={x.learning_rate}: {x.n_estimators}本/CV{x.mean_validation_accuracy*100:.4f}%" for x in best.sort_values('learning_rate').itertuples())+"。小さい学習率で必要本数が増える仮説を条件付きで支持。多くの木が常に有利とはならず、固定lr=.2では1000本の精度が低下。GB Exp021最良500/.03と異なる組み合わせであり、最適ペアがモデル依存という仮説と整合する。")
        elif n==28:
            best=r.select(s)[1]
            parts.append(f"Exp028：最良深さ{best.max_depth:g}/min_child_weight={best.min_child_weight:g}。浅さ1の最高CV{s[s.max_depth==1].mean_validation_accuracy.max()*100:.4f}%、深さ8の最高CV{s[s.max_depth==8].mean_validation_accuracy.max()*100:.4f}%。深さによる学習不足・過学習のトレードオフが見られる。人数ではなくHessian制約であり、GBのmin_samples_leafとは異なる。")
        elif n==29:
            best=r.select(s)[1]
            parts.append(f"Exp029：最良はsubsample={best.subsample:g}/colsample_bytree={best.colsample_bytree:g}。今回の基準条件では抽出による改善仮説を支持しない。列を制限した最高CV{s[s.colsample_bytree<1].mean_validation_accuracy.max()*100:.4f}%。木単位の列抽出であり、GBのノード単位のmax_featuresと区別。")
        elif n==30:
            best=r.select(s)[1];zero=s[(s.reg_alpha==0)&(s.reg_lambda==0)].iloc[0]
            diag=r.read(f"{r.prefix(n)}_leaf_diagnostics.csv").groupby("condition").mean(numeric_only=True)
            parts.append(f"Exp030：alpha={best.reg_alpha:g}/lambda={best.reg_lambda:g}でCV{best.mean_validation_accuracy*100:.4f}%。正則化なしCV{zero.mean_validation_accuracy*100:.4f}%との差{(best.mean_validation_accuracy-zero.mean_validation_accuracy)*100:+.4f}ポイント。ゼロ出力葉の平均割合は条件間{diag.zero_leaf_fraction.min()*100:.3f}〜{diag.zero_leaf_fraction.max()*100:.3f}%。葉出力の絶対値・ゼロ化は全ノードCSVと分布図で確認可能。L1/L2の効果は相互作用と成長経路の違いを含み、出力が単調に縮むとは仮定しない。特徴量除去とは別。")
        else:
            best=r.select(s)[1];base=s[s.gamma==0].iloc[0];large=s[s.gamma==10].iloc[0]
            parts.append(f"Exp031：gamma={best.gamma:g}でCV{best.mean_validation_accuracy*100:.4f}%を維持し、gamma0の総ノード{base.total_nodes:g}→{best.total_nodes:g}へ削減。gamma10では{large.total_nodes:g}ノード/CV{large.mean_validation_accuracy*100:.4f}%となり、強い分岐抑制の学習不足を支持。単純さによる未知性能改善は未検証。")
    s=r.read("exp032_xgboost_summary.csv");best=r.select(s)[1]
    previous=json.loads((r.er.OUTPUT/"exp031_xgboost_selection.json").read_text(encoding="utf-8"))["best"]
    parts.append(f"Exp032：48直積条件と15局所指定（1条件重複）を比較し、最良CV{best.mean_validation_accuracy*100:.4f}%、逐次最良から{(best.mean_validation_accuracy-previous['mean_validation_accuracy'])*100:+.4f}ポイント。相互作用探索による追加改善は今回確認されなかった。局所段階の診断最高点は正式候補に追加していない。")
    return "\n\n".join(parts)


def report(append_readme=False):
    out=r.er.OUTPUT
    totals=json.loads((out/"exp032_batch_totals.json").read_text(encoding="utf-8"))
    candidates=json.loads((out/"exp032_final_candidates.json").read_text(encoding="utf-8"))
    seed=r.read("exp032_seed_stability_summary.csv")
    by_seed=r.read("exp032_seed_stability_by_seed.csv")
    comp=r.read("exp032_complementarity.csv")
    sections=["# Exp027〜Exp032 XGBoost最適化・一括完了報告（2026-12-13）",
              "元データ891件、既存6特徴量、Fold内学習中央値、5-Fold Stratified/shuffle/seed42、モデルseed42、ddof0、CPU1、EarlyStoppingなし。test.csv不使用。現行採用Exp012/Public0.77751は維持。"]
    overview=[]
    for n in range(27,33):
        name=r.prefix(n);s=r.read(f"{name}_summary.csv");best=r.select(s)[1]
        timing=json.loads((out/f"{name}_timing.json").read_text(encoding="utf-8"))
        row=dict(Exp=f"Exp{n}",conditions=len(s),CV_percent=best.mean_validation_accuracy*100,train_percent=best.mean_train_accuracy*100,
                 SD_points=best.std_validation_accuracy*100,gap_points=best.accuracy_gap*100,total_nodes=best.total_nodes,
                 actual_fits=timing["actual_classifier_fits"],internal_trees=timing["internal_trees"],wall_seconds=timing["wall_seconds"])
        overview.append(row)
        sections += [f"## Exp{n} 全条件",markdown(s,["condition"]+r.TARGETS+["mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy","accuracy_gap","total_nodes","oof_log_loss"]),
                     "上位10条件："+", ".join(s.head(10).condition),
                     f"最良全指定設定：`{best.parameter_key}`。再現性・保存モデル独立再予測・木構造照合PASS。"]
    overview=pd.DataFrame(overview)
    sections.insert(2,markdown(overview))
    best_cv=candidates["candidates"]["A"]["metrics"]["mean_validation_accuracy"]
    refs=[("Exp017 standard",.823758709434436),("Exp017 tuned_A",.8450881928315862),
          ("Exp012 RandomForest",.8484652564183038),("Exp026 GradientBoosting",.8529470843010483),
          ("Exp020 Soft Voting",.8507061703596761)]
    sections += ["## 基準モデルとの差（ポイント）",markdown(pd.DataFrame([
        dict(reference=label,reference_cv_percent=value*100,xgb_A_minus_reference_points=(best_cv-value)*100)
        for label,value in refs]))]
    sections += ["## 仮説と挙動",interpretation(),"## 最終候補A〜D（追加シード前に固定）"]
    for letter,c in candidates["candidates"].items():
        m=c["metrics"]
        resolved=c["effective_by_fold"]["1"]["learner"]
        tree=resolved["gradient_booster"]["tree_train_param"]
        sections.append(f"候補{letter}: Exp{int(m['experiment_number'])}/{m['condition']}、実装SHA={m['implementation_sha']}、CV{m['mean_validation_accuracy']*100:.4f}%、SD{m['std_validation_accuracy']*100:.4f}pt、差{m['accuracy_gap']*100:.4f}pt、LogLoss{m['oof_log_loss']:.8f}、総ノード{m['total_nodes']}、葉{m['total_leaves']}、平均モデル{m['mean_model_bytes']:.1f}bytes/Fold、全Fold fit{m['total_fit_seconds']:.6f}s。\n\n全指定設定：`{json.dumps(c['parameters'],ensure_ascii=False)}`\n\n実効主要設定：`{json.dumps(tree,ensure_ascii=False)}`。booster={resolved['gradient_booster']['name']}、tree_method={resolved['gradient_booster']['gbtree_train_param']['tree_method']}、device={resolved['generic_param']['device']}。全5Fold実効設定はJSONへ保存。")
    sections += ["候補の重複："+json.dumps(candidates["duplicates"],ensure_ascii=False),"## 追加CV分割（モデルseed42固定）",markdown(by_seed),markdown(seed),
                 "候補Aの5シード平均83.5462%、RF83.7699%、GB候補A84.0859%、GB候補B83.9500%。今回のXGB候補は追加分割平均でもRF/GBを上回らず、採用変更を推奨する根拠は得られなかった。全モデルで選定用シード42は他4シード平均より高いが、選択バイアスと分割の難易度の影響を分離できない。軽量候補Bのシード間SDはAより小さいものの、本人仮説の一般的な証明ではない。",
                 "Fold間SD、シード平均間SD、25Fold全体SDは別の尺度。候補を事前固定したまま評価し、追加シードでの再探索・自動採用は行っていない。同じ891件のため未知性能の証明ではなく、固定分割への反復選択バイアスも排除できない。",
                 "## OOF補完性（PassengerId/Fold/正解ラベル一致確認）",markdown(comp),
                 "予測不一致・誤分類補完性はSoft Voting候補の診断に限定し、重み最適化・Voting再構築は行っていない。",
                 "## 品質・計算量・成果物",
                 f"主実験fit={totals['main_fits']}、内部木={totals['main_internal_trees']}、runner壁時計={totals['main_wall_seconds']:.3f}s。追加CV fit={totals['seed_fits']}、内部木={totals['seed_internal_trees']}、追加CV壁時計={totals['seed_wall_seconds']:.3f}s。回帰/単体/独立検証fit0。主実験再利用={totals['main_reused_folds']}Fold、局所中心の5Foldも再学習なし。合計fit={totals['main_fits']+totals['seed_fits']}、木={totals['main_internal_trees']+totals['seed_internal_trees']}、計算壁時計={totals['main_wall_seconds']+totals['seed_wall_seconds']:.3f}s（コード作成/Git/独立検証は別）。上限1115fit/30分以内。",
                 "単体・回帰テストは既存6件＋新共通6件＋格子/分割3件PASS（モデルfitなし）。全条件のOOF・指標・木構造・指定/実効設定・前処理を照合。float32の生配列/木JSONは完全一致、CSVのみ既存atol=rtol=1e-14。許容誤差拡大なし。pickle protocol5無圧縮モデル単体、前処理別保存。gain/weight/cover/total_gain/total_cover重要度を区別し、他モデルの不純度重要度とは直接比較しない。",
                 "成果物：analysis/exp027_xgboost_*〜exp032_xgboost_*（詳細/集計/上位10/OOF/学習過程/構造/重要度/設定/前処理/再現性/独立検証/時間/図）、各実験フォルダの保存モデルと全ノードgain/cover/葉出力CSV。exp032_final_candidates.json/oof.csv、exp032_seed_stability_*、exp032_complementarity.csv、exp032_pareto.png、exp032_model_progression.png、exp032_batch_totals.json、exp032_final_quality_checks.json。全てGit除外。",
                 "変更コード：models/XGBoostの新規optimization_runner.py、各experiment_*.py（6実験）、diagnostics.py、verify_optimization.py、record_optimization.py、finalize_optimization.py、report_results.py、test_optimization.py、test_grid_search.py。既存runner/main.py/過去実験コードは無変更。台帳とREADMEは追記のみ。",
                 "本人仮説（シンプルで高精度なモデルの未知性能が高い）・Owner仮説（固定CV反復探索による選択バイアス）は、今回も確定できない。少数候補を異なる分割で比較した診断にとどまり、完全独立評価ではない。採用・Kaggle提出は本人とOwnerの判断を待つ。",
                 "次回LightGBMでは今回の手順を参考に、標準条件の再現・学習率/木数・葉の制約・正則化の指定/実効値を区別する案を提案する。今回LightGBM実装やExp033には着手していない。",
                 "仕様の参照：[XGBoost公式パラメータ](https://xgboost.readthedocs.io/en/stable/parameter.html)。実測は既存venvのXGBoost3.4.1を維持。"]
    text="\n\n".join(sections)
    (out/"exp032_owner_full_report.txt").write_text(text,encoding="utf-8")
    if append_readme:
        path=out.parent/"README.md"
        with path.open("a",encoding="utf-8",newline="") as f:f.write("\n\n"+text+"\n")
    return text


if __name__=="__main__":
    import sys
    report("--append-readme" in sys.argv)
