"""最終比較・可視化・Owner向け報告を保存する。"""
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

from voting_search import Evaluation, OUT, NAMES, SEEDS, er, ranked, read
from voting_inputs import load_json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BRANCHES = ("equal-representatives", "candidate-combinations", "integer-weights", "optimize-weights")
BASE = "70b1868a284832871c01094e577d951eaa284c30"


def git(*args):
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8").strip()


def protect(capture=False):
    manifest = OUT / "exp047_voting_preservation.json"
    if capture:
        paths = [Path(path) for path in git("ls-tree", "-r", "--name-only", BASE).splitlines()]
        paths = [p for p in paths if p.name not in ("README.md", "experiments.csv")]
        for root in (OUT, er.ROOT/"data", er.ROOT/"submissions"):
            paths.extend(p for p in root.rglob("*") if p.is_file()
                         and not p.relative_to(root).parts[0].startswith(("exp047", "exp048", "exp049", "exp050")))
        er.write_json(manifest, {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    else:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        for name, digest in entries.items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
        old = git("show", f"{BASE}:001_Titanic/experiments.csv")
        with (er.ROOT/"experiments.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        previous = list(csv.DictReader(io.StringIO(old)))
        assert rows[:len(previous)] == previous and len(rows) == len(previous)+4
        return len(entries)


def plot(name, draw):
    fig, ax = plt.subplots(figsize=(11, 5))
    draw(ax)
    fig.tight_layout()
    fig.savefig(OUT/f"exp050_voting_{name}.png", dpi=140)
    plt.close(fig)


def results():
    ev = Evaluation()
    tables = {n: read(f"exp{n:03d}_voting_results.csv") for n in range(47, 51)}
    best = {n: frame.iloc[0] for n, frame in tables.items()}
    comparison = []
    changes = []
    oofs = []
    single = []
    for name, p in zip(NAMES, ev.matrix):
        single.append(dict(model=name, **ev.metrics(p[None, :])))
    singles = pd.concat([pd.DataFrame(row) for row in single], ignore_index=True)
    singles.to_csv(OUT/"exp050_voting_single_models.csv", index=False)
    rf = ev.matrix[NAMES.index("RF")].reshape(5, -1)
    comparison.append(dict(model="Exp012", cv_accuracy=singles.iloc[1].cv_accuracy, mean_accuracy=singles.iloc[1].mean_accuracy))
    exp020 = np.load(OUT/"exp050_voting_exp020_reference.npy")
    old_metrics = ev.metrics(exp020.reshape(1, -1))
    comparison.append(dict(model="Exp020", cv_accuracy=old_metrics["cv_accuracy"][0],
                           mean_accuracy=old_metrics["mean_accuracy"][0]))
    for number, row in best.items():
        names = row.configuration.split("+")
        weights = np.array([json.loads(row.weights)])
        raw = np.array([json.loads(row.integer_weights)]) if number == 49 else None
        p = ev.blend(names, weights, raw)
        for key in ("mean_accuracy", "log_loss", "cv_accuracy"):
            np.testing.assert_allclose(ev.metrics(p)[key][0], row[key], atol=1e-14, rtol=0)
        comparison.append(dict(model=f"Exp{number:03d}", cv_accuracy=row.cv_accuracy, mean_accuracy=row.mean_accuracy))
        for i, seed in enumerate(SEEDS):
            prob = p.reshape(5, -1)[i]
            correct = (prob > .5) == ev.labels
            oofs.append(pd.DataFrame(dict(experiment=number, seed=seed, PassengerId=ev.ids, fold=ev.folds[i],
                                         actual=ev.labels.astype(int), probability=prob, prediction=prob > .5)))
            baselines = {"Exp012": rf[i], "Exp020": exp020[i]}
            for name, reference in baselines.items():
                old = (reference > .5) == ev.labels
                changes.append(dict(experiment=number, seed=seed, reference=name,
                                    wrong_to_correct=int((~old & correct).sum()), correct_to_wrong=int((old & ~correct).sum()),
                                    both_correct=int((old & correct).sum()), both_wrong=int((~old & ~correct).sum())))
    five = pd.DataFrame(comparison)
    pd.DataFrame(changes).to_csv(OUT/"exp050_voting_corrections.csv", index=False)
    five.to_csv(OUT/"exp050_voting_comparison.csv", index=False)
    pd.concat(oofs, ignore_index=True).to_csv(OUT/"exp050_voting_best_oof.csv", index=False)
    equal = tables[48]
    plot("model_count_distribution", lambda a: (a.boxplot([100*equal[equal.model_count == n].mean_accuracy for n in range(2, 7)]),
         a.set(xlabel="Model count (positions 1–5 = 2–6)", ylabel="5-seed mean accuracy (%)")))
    plot("equal_ranking", lambda a: (a.plot(np.arange(1, len(equal)+1), 100*equal.mean_accuracy),
         a.set(xlabel="Equal voting rank", ylabel="5-seed mean accuracy (%)")))
    plot("accuracy_logloss", lambda a: (a.scatter(equal.log_loss, equal.mean_accuracy, s=6), a.set(xlabel="OOF LogLoss", ylabel="5-seed mean accuracy")))
    top = equal.head(30)
    variants = [ranked(tables[n]).drop_duplicates("configuration").set_index("configuration").loc[top.configuration].mean_accuracy for n in (48, 49, 50)]
    pd.DataFrame(dict(configuration=top.configuration, equal=variants[0].to_numpy(),
                      integer=variants[1].to_numpy(), learned=variants[2].to_numpy())).to_csv(
        OUT/"exp050_voting_top30_comparison.csv", index=False)
    def compare_top(ax):
        for name, values in zip(("Equal", "Integer", "SLSQP"), variants):
            ax.plot(range(1, 31), 100*values, ".-", label=name)
        ax.set(xlabel="Exp048 rank", ylabel="5-seed mean accuracy (%)")
        ax.legend()
    plot("top30_comparison", compare_top)
    selected = best[49]
    plot("weights", lambda a: (a.bar(selected.configuration.split("+"), json.loads(selected.weights)), a.set(ylabel="Normalized weight", title="Exp049 leading combination")))
    def seed_plot(ax):
        ax.plot(SEEDS, 100*np.array(json.loads(singles.iloc[1].seed_accuracy)), ".-", label="Exp012")
        ax.plot(SEEDS, 100*np.array(json.loads(old_metrics["seed_accuracy"][0])), ".-", label="Exp020")
        for number, row in best.items():
            ax.plot(SEEDS, 100*np.array(json.loads(row.seed_accuracy)), ".-", label=f"Exp{number:03d}")
        ax.set(xlabel="CV split seed", ylabel="Accuracy (%)", xticks=SEEDS)
        ax.legend()
    plot("seed_comparison", seed_plot)
    def compare(ax):
        x = np.arange(len(five))
        ax.bar(x-.18, 100*five.cv_accuracy, .36, label="Seed 42")
        ax.bar(x+.18, 100*five.mean_accuracy, .36, label="5-seed mean")
        ax.set(xticks=x, xticklabels=five.model, ylabel="Accuracy (%)", ylim=(80, 89))
        ax.legend()
    plot("experiment_comparison", compare)
    plot("accuracy_model_count", lambda a: (a.scatter(equal.model_count, equal.mean_accuracy, s=7),
         a.set(xlabel="Number of models", ylabel="5-seed mean accuracy")))
    modes = tables[50].pivot(index="configuration", columns="initialization",
                            values=["final_objective", "mean_accuracy", "converged", "weights"])
    modes.to_csv(OUT/"exp050_voting_initialization_comparison.csv")
    for row in tables[50].itertuples():
        weights = np.array(json.loads(row.weights))
        assert np.all(weights >= 0) and abs(weights.sum()-1) <= 1e-12 and row.converged
    er.write_json(OUT/"exp050_voting_convergence.json",
                  dict(converged=int(tables[50].converged.sum()),
                       max_objective_delta=float(abs(modes["final_objective"]["equal"]-modes["final_objective"]["integer"]).max()),
                       zero_weight_solutions=int(tables[50].zero_models.notna().sum())))
    return tables, best, five


def report(write_readme=False):
    tables, best, five = results()
    source = load_json("exp047_voting_sources.json")
    definitions = source["definitions"]
    manifest = []
    for n, suffix in enumerate(BRANCHES, 47):
        branch = f"titanic/stacking/exp{n:03d}-{suffix}"
        local = git("rev-parse", branch)
        remote = git("ls-remote", "origin", f"refs/heads/{branch}").split()
        manifest.append(dict(branch=branch, local=local, remote=remote[0] if remote else None,
                             match=bool(remote and local == remote[0])))
    if not write_readme:
        assert all(x["match"] for x in manifest)
    timing = {n: load_json(f"exp{n:03d}_voting_timing.json") for n in tables}
    expected = 20*(read("exp016_references_summary.csv").query("condition == 'DT'").iloc[0].mean_fit_seconds
                   +definitions["GB_C"]["metrics"]["mean_fit_seconds"])
    convergence = load_json("exp050_voting_convergence.json")
    baseline_time = load_json("exp050_voting_reference_timing.json")
    parts = ["Titanic Exp047〜050 探索結果（2026-12-18）", five.to_string(index=False),
             "Exp012 Public 0.77751、Exp020 Public 0.77033。Exp020はseed42を再利用し、他の4シードを保存済み設定で補完。"
             "Fold精度の平均を各seedのAccuracyとし、LogLoss・ROC-AUC・Precision・Recall・F1は5シードの連結OOFで計算。",
             f"OOF再利用72/80ブロック、追加40fit（DTとGB_Cのseed43〜46）。取得・検証の実測 {source['wall_seconds']:.3f}秒。"
             f"保存元の平均fit時間から換算した追加学習の目安 {expected:.3f}秒（後から算出）。"
             f"追加fitと推論の実測合計 {sum(x['fit_and_predict_seconds'] for x in source['fits']):.3f}秒。"
             f"Exp020比較の補完は追加{baseline_time['additional_fits']}fit、同一設定の再利用{baseline_time['reused_folds']}Fold、"
             f"実測{baseline_time['wall_seconds']:.3f}秒。",
             "Exp047〜050はいずれも探索。Exp050の目的関数と精度評価は同一OOFを使用。既存候補自体の選択によるバイアスも残る。"
             "Exp051は構成・候補・重みの選択を外側評価から隔離し、既存候補のハイパーパラメータ選択も評価設計に含める。",
             json.dumps(timing, ensure_ascii=False),
             "同率判定ではFold正解数から整数でAccuracyとシード間SDを集計し直して再探索した。"
             "再探索では個別モデルの学習は発生していない。SLSQP収束比較 "+json.dumps(convergence),
             "候補定義と保存先はexp047_voting_sources.json、元のExp026/032/039/046候補JSONおよび各実験のmodelsディレクトリ。"]
    cols = ["configuration", "weights", "cv_accuracy", "mean_accuracy", "seed_sd", "log_loss"]
    for n, frame in tables.items():
        parts.append(f"Exp{n:03d} 上位10\n"+frame[cols].head(10).to_string(index=False))
    best_loss = tables[50].sort_values("log_loss").iloc[0]
    parts.append("Exp050 最小LogLoss条件\n"+best_loss[cols].to_string())
    parts.append("Exp051への引き継ぎ候補は、Exp049のAccuracy最良、Exp048の等重み最良、"
                 "Exp050のLogLoss最良、および既存Exp012・Exp020。独立評価設計が確定してから比較する。")
    parts.append("各実験の最良構成とExp050最小LogLoss候補の設定・5シード別精度")
    for label, row in [(f"Exp{n}", row) for n, row in best.items()]+[("Exp050 min LogLoss", best_loss)]:
        parts.append(f"{label} {row.configuration} weights={row.weights} seeds={row.seed_accuracy}")
    selected = set("+".join([row.configuration for row in best.values()]+[best_loss.configuration]).split("+"))
    settings = {name: definitions[name] for name in NAMES if name in selected}
    er.write_json(OUT/"exp050_voting_candidate_parameters.json", settings)
    compact = {}
    for name, model in settings.items():
        compact[name] = model.get("parameters", model.get("specified_by_fold", model))
        if name.startswith("CB") and "specified_by_fold" in model:
            compact[name] = model["specified_by_fold"]["1"]
    parts.extend([json.dumps(compact, ensure_ascii=False), "誤分類の補完性（seed42）",
                  read("exp050_voting_corrections.csv").query("seed == 42").to_string(index=False),
                  "QA 単体4・回帰6、Exp012/020再現、OOF整合性、各候補の計算照合。保存モデルと全実験の比較表・図はanalysisに保存。"
                  "予備探索の計測は約75秒。整数の同率判定に修正した最終探索の計測とは別に記録。"])
    if write_readme:
        with (er.ROOT/"README.md").open("a", encoding="utf-8") as file:
            file.write("\n\n### Exp047〜050 比較\n\n```text\n"+five.to_string(index=False)+"\n```\n\n"+parts[4]+"\n")
    else:
        parts.append(f"既存 {protect()} ファイルのSHA256一致と台帳旧行の一致を確認。")
        parts.append(pd.DataFrame(manifest).to_string(index=False))
        parts.append("最終記録 "+git("rev-parse", "HEAD"))
        parts.append("Owner受領確認コード SV-EXP047-050-"+git("rev-parse", "--short=7", "HEAD"))
    (OUT/"exp050_owner_full_report.txt").write_text("\n\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    if "--capture" in sys.argv:
        protect(capture=True)
    else:
        report(write_readme="--append" in sys.argv)
