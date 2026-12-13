"""検証済み結果を既存台帳へ追記する。過去のCSV行を再保存し直さない。"""
from pathlib import Path
import sys
import json
import csv
import io
import subprocess
import optimization_runner as runner

NAMES = {27:"learning_rate × n_estimators",28:"max_depth × min_child_weight",29:"subsample × colsample_bytree",
         30:"reg_alpha × reg_lambda",31:"gamma",32:"combined grid and local search"}
BRANCHES = {27:"learning-rate-n-estimators",28:"tree-structure",29:"sampling",30:"regularization",31:"gamma",32:"grid-search"}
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
        27:"小さい学習率には補正段階の追加が必要となる場合がある。木数増加の効果は単調ではない。Exp021のGBとの比較はモデル条件の違いを含む。",
        28:"min_child_weightは人数ではなくHessian合計の下限制約。GBのmin_samples_leafと同じ数値でも同義ではない。浅い木の学習不足と深い木の過学習を精度差・構造で比較。",
        29:"subsampleは行抽出、colsample_bytreeは木単位の列抽出。GBのmax_featuresのノード単位抽出とは異なる。6列での列制限の効果を測定。",
        30:"L1は葉出力のゼロ化、L2は出力の縮小に関係する。入力特徴量の削除と混同しない。葉出力とノード数は別々に評価。",
        31:"gammaによる分岐抑制と精度・複雑さを比較。シンプルなモデルが未知性能でも高いという本人仮説は固定CVだけでは証明できない。",
        32:"逐次最良を含む事前規則の直積と局所探索。候補A〜Dは追加CVシード評価前に固定し、その結果を使った再探索・自動採用は行わない。"}[number]
    notes = (f"探索={json.dumps(runner.SEARCH.get(number,{'grid':'top3×2×2×2×2','local':'5 tree counts×3 rates; floor(x+0.5)'}),ensure_ascii=False)}; "
             f"best={best['condition']}; 指定値と実効設定を別保存。CV=Stratified5Fold/shuffle/seed42、Fold学習中央値、ddof0、CPU1、EarlyStoppingなし。"
             f"全{len(s)}検証済み条件、実fit={timing['actual_classifier_fits']}、内部木={timing['internal_trees']}、再利用Fold={timing['reused_folds']}、壁時計={timing['wall_seconds']:.3f}s。"
             f"SD={best['std_validation_accuracy']:.12f}; gap={best['accuracy_gap']:.12f}; simple={simple['condition']}; "
             f"Exp017最良差={(best['mean_validation_accuracy']-.8450881928315862)*100:+.4f}pt。{hypothesis} {LIMITATION}")
    if number==32:
        notes += " 最終候補・追加CV分割・補完性はexp032_final_candidates.json/seed_stability_summary.csv/complementarity.csvを参照。"
    path = root/"experiments.csv"
    old = path.read_text(encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(old)))
    assert all(r["experiment_id"] not in [f"Exp{number:03d}",f"{number:03d}"] for r in rows)
    fields = list(rows[0])
    row = dict.fromkeys(fields,"")
    row.update(experiment_id=f"Exp{number:03d}",date="2026-12-13",experiment_name=f"XGBoost {NAMES[number]}",model="XGBClassifier",
               parameters=json.dumps(selected["best_parameters"],ensure_ascii=False),features=", ".join(runner.er.BASE),
               train_accuracy=f"{best['mean_train_accuracy']:.12f}",validation_accuracy=f"{best['mean_validation_accuracy']:.12f}",
               kaggle_score="",parent_experiment="Exp017" if number==27 else f"Exp{number-1:03d}",status="completed",notes=notes,git_commit=sha,git_tag="")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer,fieldnames=fields,lineterminator="\n");writer.writerow(row)
    with path.open("a",encoding="utf-8",newline="") as f:
        if not old.endswith("\n"):f.write("\n")
        f.write(buffer.getvalue())
    assert list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))[:-1] == rows
    content = (f"\n\n## Exp{number:03d}｜XGBoost {NAMES[number]}（2026-12-13）\n\n"
               f"目的：対象パラメータの効果、過学習・計算量を比較する。{hypothesis}\n\n"
               f"実行：`.venv/Scripts/python.exe models/XGBoost/experiment_{ {27:'learning_rate_n_estimators',28:'tree_structure',29:'sampling',30:'regularization',31:'gamma',32:'grid_search'}[number] }.py`。"
               "全891件・既存6特徴量・同じStratified 5-Fold/seed42、Fold内中央値補完、CPU1、EarlyStoppingなし。test.csvは使用しない。\n\n"
               f"最良={best['condition']}、CV={best['mean_validation_accuracy']*100:.4f}%、学習={best['mean_train_accuracy']*100:.4f}%、"
               f"Fold SD={best['std_validation_accuracy']*100:.4f}ポイント、学習検証差={best['accuracy_gap']*100:.4f}ポイント。"
               f"0.2ポイント以内の最少ノード候補={simple['condition']}。\n\n"
               f"実装SHA：`{sha}`。{len(s)}条件、実fit {timing['actual_classifier_fits']}、内部木{timing['internal_trees']}本、"
               f"再利用{timing['reused_folds']}Fold、実行{timing['wall_seconds']:.3f}秒。独立保存モデル再予測・指標再集計・木構造照合PASS、追加検証fit0。\n\n"
               f"成果物：`analysis/{name}_*`（詳細/集計/上位10/OOF/学習過程/木構造/重要度/葉診断/指定・実効設定/前処理/再現性/独立検証/時間/グラフ）、"
               f"`analysis/{name}/models`（pickle protocol5無圧縮）、各Fold全ノードgain/cover/葉出力CSV。全てGit除外。"
               "gain/weight/cover重要度は他モデルの不純度重要度と同じ尺度ではない。\n\n"
               +table(s)+f"\n\n{LIMITATION}\n")
    with (root/"README.md").open("a",encoding="utf-8",newline="") as f:f.write(content)
    (output/f"{name}_report.txt").write_text(content,encoding="utf-8")
    print(f"Recorded Exp{number}; implementation {sha}")


if __name__ == "__main__":
    record(int(sys.argv[1]))
