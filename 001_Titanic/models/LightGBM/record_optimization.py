"""検証済み結果を既存台帳へ追記する。過去のCSV行を再保存し直さない。"""
from pathlib import Path
import sys
import json
import csv
import io
import subprocess
import optimization_runner as runner

NAMES = {33:"learning_rate × n_estimators",34:"num_leaves × max_depth",35:"min_child_samples × min_child_weight",36:"subsample × colsample_bytree",37:"reg_alpha × reg_lambda",38:"min_split_gain",39:"combined grid and local search"}
BRANCHES = {}
LIMITATION = "固定CVの反復探索による選択バイアスが残る。未知性能の向上・統計的有意差を保証しない。現行採用Exp012/Public0.77751を維持。"


def table(frame):
    cols = ["condition"]+runner.TARGETS+["mean_train_accuracy","mean_validation_accuracy","std_validation_accuracy","accuracy_gap","total_nodes","oof_log_loss"]
    rows = ["|"+"|".join(cols)+"|", "|"+"|".join("---" for _ in cols)+"|"]
    for _,row in frame.iterrows():
        rows.append("|"+"|".join(str(row[c]) if isinstance(row[c],str) else f"{row[c]:.8g}" for c in cols)+"|")
    return "\n".join(rows)


def record(number):
    output = runner.er.OUTPUT
    root = output.parent
    name = runner.prefix(number)
    verify = json.loads((output/f"{name}_independent_verification.json").read_text(encoding="utf-8"))
    assert verify["status"]=="PASS"
    selected = json.loads((output/f"{name}_selection.json").read_text(encoding="utf-8"))
    timing = json.loads((output/f"{name}_timing.json").read_text(encoding="utf-8"))
    s = runner.read(f"{name}_summary.csv")
    best,simple = selected["best"],selected["simple"]
    sha = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    hypothesis = {
        33:"学習率と木数の相互作用、指定木数と実際の木数、警告を区別して評価。段階別最高点は診断のみ。",
        34:"Leaf-wiseは葉数と深さを別に評価。正の深さではnum_leaves<=2**max_depthを満たす候補のみ比較。",
        35:"min_child_samplesはサンプル制約、min_child_weightはHessian合計制約。近似により指定人数未満の葉が存在しても不良とは限らない。",
        36:"subsample<1ではsubsample_freq=1、subsample=1では0。指定率と実際の抽出行は混同しない。",
        37:"L1/L2の葉出力抑制と木構造の変化を別に評価。特徴量除去とは解釈しない。",
        38:"min_split_gainの分岐抑制と木数・警告・学習不足を評価。XGBoost gammaと数値尺度の同一性を仮定しない。",
        39:"逐次最良を含む事前順位の直積と局所探索。候補A〜Dは別CV分割評価前に固定。追加シードは既に参照済みの同じ891件で、独立評価ではない。"}[number]
    notes = (f"探索={json.dumps(runner.SEARCH.get(number,{'grid':'top3×2×2×2×2×2','local':'5 tree counts×3 rates; floor(x+0.5)'}),ensure_ascii=False)}; "
             f"best={best['condition']}; 指定値と実効設定を別保存。CV=Stratified5Fold/shuffle/seed42、Fold学習中央値、ddof0、CPU1、EarlyStoppingなし。"
             f"全{len(s)}検証済み条件、実fit={timing['actual_classifier_fits']}、内部木={timing['internal_trees']}、再利用Fold={timing['reused_folds']}、壁時計={timing['wall_seconds']:.3f}s。"
             f"警告総数={int(best['warning_count'])}; actual_trees={int(best['total_actual_trees'])}/5Fold; SD={best['std_validation_accuracy']:.12f}; gap={best['accuracy_gap']:.12f}; simple={simple['condition']}; "
             f"Exp018標準差={(best['mean_validation_accuracy']-.8316238779737619)*100:+.4f}pt。{hypothesis} {LIMITATION}")
    if number==39:
        notes += " 最終候補・追加CV分割・補完性はexp039_final_candidates.json/seed_stability_summary.csv/complementarity.csvを参照。"
        if timing.get("discarded_fits"):
            notes += " native学習率の小数表示照合で保存前破棄1fitを実fit数に含む。指定値・backend入力値は完全一致、native表示は既存1e-14以内。予測許容幅・探索範囲は変更なし。内部木数は保存成功分であり、破棄1fitの木数は取得不能。"
    path = root/"experiments.csv"
    old = path.read_text(encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(old)))
    assert all(r["experiment_id"] not in [f"Exp{number:03d}",f"{number:03d}"] for r in rows)
    fields = list(rows[0])
    row = dict.fromkeys(fields,"")
    row.update(experiment_id=f"Exp{number:03d}",date="2026-12-14",experiment_name=f"LightGBM {NAMES[number]}",model="LGBMClassifier",
               parameters=json.dumps(selected["best_parameters"],ensure_ascii=False),features=", ".join(runner.er.BASE),
               train_accuracy=f"{best['mean_train_accuracy']:.12f}",validation_accuracy=f"{best['mean_validation_accuracy']:.12f}",
               kaggle_score="",parent_experiment="Exp018" if number==33 else f"Exp{number-1:03d}",status="completed",notes=notes,git_commit=sha,git_tag="")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer,fieldnames=fields,lineterminator="\n");writer.writerow(row)
    with path.open("a",encoding="utf-8",newline="") as f:
        if not old.endswith("\n"):f.write("\n")
        f.write(buffer.getvalue())
    assert list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))[:-1] == rows
    content = (f"\n\n## Exp{number:03d}｜LightGBM {NAMES[number]}（2026-12-14）\n\n"
               f"目的：対象パラメータの効果、過学習・計算量を比較する。{hypothesis}\n\n"
               f"実行：`.venv/Scripts/python.exe models/LightGBM/experiment_{ {33:'learning_rate_n_estimators',34:'tree_structure',35:'leaf_constraints',36:'sampling',37:'regularization',38:'min_split_gain',39:'grid_search'}[number] }.py`。"
               "全891件・既存6特徴量・同じStratified 5-Fold/seed42、Fold内中央値補完、CPU1、EarlyStoppingなし。test.csvは使用しない。\n\n"
               f"最良={best['condition']}、CV={best['mean_validation_accuracy']*100:.4f}%、学習={best['mean_train_accuracy']*100:.4f}%、"
               f"Fold SD={best['std_validation_accuracy']*100:.4f}ポイント、学習検証差={best['accuracy_gap']*100:.4f}ポイント。"
               f"0.2ポイント以内の最少ノード候補={simple['condition']}。\n\n"
               f"実装SHA：`{sha}`。{len(s)}条件、実fit {timing['actual_classifier_fits']}、内部木{timing['internal_trees']}本、"
               f"再利用{timing['reused_folds']}Fold、実行{timing['wall_seconds']:.3f}秒。独立保存モデル再予測・指標再集計・木構造照合PASS、追加検証fit0。\n\n"
               f"成果物：`analysis/{name}_*`（詳細/集計/上位10/OOF/学習過程/木構造/重要度/葉診断/指定・実効設定/前処理/再現性/独立検証/時間/グラフ）、"
               f"`analysis/{name}/models`（pickle protocol5無圧縮）、各Fold全ノードgain/Hessian/人数/葉出力CSV。全てGit除外。"
               "split/gain重要度は他モデルの不純度重要度と同じ尺度ではない。\n\n"
               +table(s)+f"\n\n{LIMITATION}\n")
    with (root/"README.md").open("a",encoding="utf-8",newline="") as f:f.write(content)
    (output/f"{name}_report.txt").write_text(content,encoding="utf-8")
    print(f"Recorded Exp{number}; implementation {sha}")


if __name__ == "__main__":
    record(int(sys.argv[1]))
