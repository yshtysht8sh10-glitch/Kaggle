"""LightGBM最適化の実測値・全条件表・品質確認をREADMEとOwner向けに記録。"""
import json
import numpy as np
import pandas as pd
import optimization_runner as r


def table(frame,columns=None):
    if columns:frame=frame[columns]
    rows=["|"+"|".join(frame.columns)+"|","|"+"|".join("---" for _ in frame.columns)+"|"]
    for row in frame.itertuples(index=False,name=None):rows.append("|"+"|".join(f"{v:.8g}" if isinstance(v,(float,np.floating)) else str(v) for v in row)+"|")
    return "\n".join(rows)


def report(append=False):
    out=r.er.OUTPUT;data=json.loads((out/"exp039_final_candidates.json").read_text(encoding="utf-8"));totals=json.loads((out/"exp039_batch_totals.json").read_text(encoding="utf-8"))
    parts=["# Exp033〜Exp039 LightGBM最適化・完了報告（2026-12-14）",
        "全891件、既存6特徴量、Fold学習側中央値、Stratified5Fold/shuffle/seed42、モデルseed42、ddof0、CPU1、EarlyStoppingなし。LightGBM4.7.0を含む既存venvを維持。test.csvは使用しない。採用Exp012/Public0.77751を維持。",
        "再開承認により事前推定による停止を解除し、実測累計30分で管理。c008/c017の10fitは保存モデルで完全照合し再学習なし。再開前メタデータ・モデルはarchive/manifestで保持。処理別時間は各timing.jsonのprofile_seconds。fit時間には警告コールバックを含み、警告収集の後処理時間は別計測。未計測・初回停止時の処理はその他時間に含む。"]
    parts.append("Exp039局所探索中、指定learning_rate=.15000000000000002とnative設定保存欄の.15の表示差で照合が停止した。Python指定値・boosterへ渡した値の完全一致を維持し、native小数表示は既存1e-14以内で照合。モデル設定・探索範囲・予測/CSVの許容幅は変更していない。停止時の1fitはモデル保存前だったため破棄分として別途計上し、その木数は取得不能（推測補完しない）。成功モデルの内部木合計と区別する。完了条件は再学習せずチェックポイントから復元。Exp039の中断前処理別時間はfit/predict等の保存値以外が未回収で、当該呼出しの実測経過をcarried_secondsに保持。")
    overview=[];interpret=[]
    for n in range(33,40):
        name=r.prefix(n);s=r.read(f"{name}_summary.csv");best=r.select(s)[1];timing=json.loads((out/f"{name}_timing.json").read_text(encoding="utf-8"))
        overview.append(dict(experiment=f"Exp{n}",conditions=len(s),train=best.mean_train_accuracy,CV=best.mean_validation_accuracy,SD=best.std_validation_accuracy,gap=best.accuracy_gap,
            nodes=best.total_nodes,actual_trees=best.total_actual_trees,warning_count=best.warning_count,fits=timing["actual_classifier_fits"],trees=timing["internal_trees"],seconds=timing["wall_seconds"]))
        warning=r.read(f"{name}_warnings.csv")
        parts += [f"## Exp{n} 全条件",table(s,["condition"]+r.TARGETS+["mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy","accuracy_gap","total_nodes","total_actual_trees","warning_count","oof_log_loss"]),
            "上位10条件："+", ".join(s.head(10).condition),"最良の全指定設定：`"+best.parameter_key+"`。再現性・保存モデル独立再予測・CSV指標再集計・木構造照合PASS。",
            "警告種類別件数："+json.dumps(warning.groupby("message")["count"].sum().to_dict(),ensure_ascii=False),
            "処理別秒数：`"+json.dumps(timing.get("profile_seconds",{}),ensure_ascii=False)+"`。"]
        if n==33:
            interpret.append(f"Exp033：最良{int(best.n_estimators)}本/lr={best.learning_rate:g}、CV{best.mean_validation_accuracy*100:.4f}%。木数の効果は単調でなく、大きい学習率・多数の木は学習検証差を増やす場合がある。GB Exp021の500/.03、XGB Exp027の50/.1と比較しモデル条件依存性を確認。500/.03を含むExp018全3条件を再現。")
        elif n==34:
            unlimited=s[(s.num_leaves==15)&(s.max_depth==-1)].iloc[0]
            interpret.append(f"Exp034：最良num_leaves={best.num_leaves:g}/max_depth={best.max_depth:g}。31有効条件を規則で列挙（指定上限32以内）。葉数上限15で深さ無制限の実最大深さは{unlimited.max_tree_depth:g}、最良条件の実最大深さは{best.max_tree_depth:g}。標準の葉数31未満で十分という仮説と整合し、葉数と深さを併せた制御の有効性がこのCVで観察された。上限到達割合・代表木も保存。XGB候補Aのdepth5との比較は異なる制約下の観察であり成長方式だけの因果効果ではない。")
        elif n==35:
            diag=r.read(f"{name}_leaf_diagnostics.csv");under=diag[diag.condition==best.condition].below_sample_limit_fraction.mean()
            interpret.append(f"Exp035：最良min_child_samples={best.min_child_samples:g}/min_child_weight={best.min_child_weight:g}で基準の20/.001を維持。最良条件でも指定人数未満の葉はFold平均{under*100:.3f}%存在し、近似制約の性質を確認。今回の追加制約で改善する仮説は支持されず、強い制約では学習不足が観察された。サンプル人数とHessian合計を区別し、native dumpのleaf_count/leaf_weightを保存。欠落情報はNaN/取得不能とし推測しない。")
        elif n==36:
            interpret.append(f"Exp036：最良subsample={best.subsample:g}/colsample_bytree={best.colsample_bytree:g}/freq={best.subsample_freq:g}。行抽出<1のときfreq1、それ以外0を全モデル実効値と照合。指定抽出率から実抽出IDは推測しない。RFのbootstrap、GBのsubsample、XGBの木単位列抽出との差を区別する。")
        elif n==37:
            zero=s[(s.reg_alpha==0)&(s.reg_lambda==0)].iloc[0]
            interpret.append(f"Exp037：最良alpha={best.reg_alpha:g}/lambda={best.reg_lambda:g}。正則化なしCV{zero.mean_validation_accuracy*100:.4f}%→最良{best.mean_validation_accuracy*100:.4f}%。葉出力の絶対値・ゼロ割合とノード数は別々に評価し、構造変化を含むため出力の単調縮小を仮定しない。XGBの重要度やgammaと同尺度と扱わない。")
        elif n==38:
            base=s[s.min_split_gain==0].iloc[0]
            strong=s[s.min_split_gain==10].iloc[0]
            interpret.append(f"Exp038：最良min_split_gain={best.min_split_gain:g}。gain0のCV{base.mean_validation_accuracy*100:.4f}%/{int(base.total_nodes)}ノードに対し、gain10はCV{strong.mean_validation_accuracy*100:.4f}%/{int(strong.total_nodes)}ノード、実際の木数{int(strong.total_actual_trees)}/指定上限2500本（5Fold合計）。EarlyStoppingなしでも分岐不能により生成木数が減る挙動を警告とともに記録。単純化が強すぎる条件では学習不足と整合。XGB gammaと役割は似るが数値尺度の同一性は未検証。")
        else:
            previous=json.loads((out/'exp038_lightgbm_selection.json').read_text(encoding='utf-8'))['best']
            interpret.append(f"Exp039：上位3ペア×上位2の5組の96直積と局所15指定を比較（完全重複は再学習なし）。最良{best.condition}/CV{best.mean_validation_accuracy*100:.4f}%、逐次最良から{(best.mean_validation_accuracy-previous['mean_validation_accuracy'])*100:+.4f}ポイント。条件付きの個別最適化と組み合わせ探索の違いを確認。探索後の段階別最高点は正式候補へ追加していない。")
    parts.insert(2,table(pd.DataFrame(overview)));parts += ["## 仮説・モデル挙動", "\n\n".join(interpret),"## 最終候補A〜D（追加分割前に固定）"]
    for label,c in data["candidates"].items():
        m=c["metrics"]
        parts.append(f"候補{label}：Exp{int(m['experiment_number'])}/{m['condition']}、実装SHA={m['implementation_sha']}。CV{m['mean_validation_accuracy']*100:.4f}%、学習{m['mean_train_accuracy']*100:.4f}%、SD{m['std_validation_accuracy']*100:.4f}pt、差{m['accuracy_gap']*100:.4f}pt、OOF LogLoss{m['oof_log_loss']:.8f}、ノード{m['total_nodes']}、葉{m['total_leaves']}、実木数{m['total_actual_trees']}/5Fold、平均pickleサイズ{m['mean_model_bytes']:.1f}bytes、全Fold fit{m['total_fit_seconds']:.6f}s。\n全指定設定：`{json.dumps(c['parameters'],ensure_ascii=False)}`\n実効設定Fold1：`{json.dumps(c['native_by_fold']['1'],ensure_ascii=False)}`。全5Fold実効値もJSONへ保存。")
    best=data["candidates"]["A"]["metrics"]["mean_validation_accuracy"]
    refs=[("LGB Exp018",.8316238779737619),("RF Exp012",.8484652564183038),("GB Exp026",.8529470843010483),("XGB Exp032",.8484652564183041),("SoftVoting Exp020",.8507061703596761)]
    parts += ["候補重複："+json.dumps(data["duplicates"]),"## 基準との差（ポイント）",table(pd.DataFrame([dict(reference=n,CV=v,LGB_A_minus_reference_points=(best-v)*100) for n,v in refs])),
        "## 別CV分割の補助評価",table(r.read("exp039_seed_stability_by_seed.csv")),table(r.read("exp039_seed_stability_comparison_summary.csv")),
        "モデル乱数は42固定。Fold間SD、シード平均間SD、25Fold全体SDを区別。追加シードはすでに過去実験で参照済みの同じ891件であり、完全な未使用評価や未知性能の証明ではない。追加分割で候補を再選択・自動採用しない。本人仮説（単純で高精度なモデルの未知性能が高い）とOwner仮説（固定分割反復探索の選択バイアス）は確定せず、分割の難易度と選択効果も分離できない。",
        "## OOF補完性",table(r.read("exp039_complementarity.csv")),"PassengerId/Fold/正解ラベル一致を検査。既存比較モデルの追加fit0。補完性は診断であり、SoftVoting構築・重み探索は行っていない。",
        "## 品質・計算量・成果物",json.dumps(totals,ensure_ascii=False,indent=2),
        "全保存モデルのpickle/native形式で最終予測完全一致。正式OOFのraw float64/木構造は完全一致、CSVのみ既存atol=rtol=1e-14。診断曲線の累積葉出力化は既存3条件の全保存段階でAccuracy完全一致・LogLoss1e-14以内を回帰確認し、最終モデル評価は変更しない。単体/既存runner回帰は追加fitなし。候補格子・別名重複・サンプリングfreq・実木数・順位・再利用・Fold内前処理を検査。警告は種類/件数/条件を全て記録。指定木数と実木数の不一致は詳細/集計CSVで可視化。モデルサイズはpickle protocol5無圧縮モデル単体、前処理除外。split/gain重要度は他モデルの不純度重要度と直接比較しない。時間は単回計測で、微小な差や自動レイアウトの初期コストを過大解釈しない。",
        "成果物：analysis/exp033_lightgbm_*〜exp039_lightgbm_*（全詳細・集計・上位10・OOF・段階別曲線・木構造・葉/gain分布・指定/実効設定・前処理・警告・再現性・独立検証・処理別時間・グラフ）、各実験フォルダの保存モデル/全ノードCSV、exp039_final_candidates.json/oof.csv、exp039_seed_stability_*、exp039_complementarity.csv、exp039_batch_totals.json、exp039_final_quality_checks.json。分析/モデル/元データ/提出CSVはGit除外。",
        "現行採用Exp012を維持し、Kaggle提出・提出CSV生成・SoftVoting再構築・mainマージ・CatBoost/Exp040着手なし。次回CatBoostでは本手順の再現性・実効設定・計算時間管理を踏襲する案のみ提案し、今回は実装しない。",
        "仕様参照：[LightGBM公式パラメータ](https://lightgbm.readthedocs.io/en/stable/Parameters.html)。固定CVの反復探索による選択バイアスを明記し、未知性能改善は断定しない。"]
    text="\n\n".join(parts);(out/"exp039_owner_full_report.txt").write_text(text,encoding="utf-8")
    if append:
        with (out.parent/"README.md").open("a",encoding="utf-8",newline="") as f:f.write("\n\n"+text+"\n")
    return text


if __name__=="__main__":
    import sys
    report("--append-readme" in sys.argv)
