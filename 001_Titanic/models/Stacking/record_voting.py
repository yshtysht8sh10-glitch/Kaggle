"""検証後の実装SHAと探索結果を実験台帳へ追記する。"""
import csv
import json
import subprocess
import sys
from pathlib import Path

from voting_inputs import OUT, er, read, load_json


def record(number):
    stats = load_json(f"exp{number:03d}_voting_timing.json")
    best = read(f"exp{number:03d}_voting_top10.csv").iloc[0]
    path = er.ROOT / "experiments.csv"
    with path.open(encoding="utf-8", newline="") as file:
        old = list(csv.DictReader(file))
    assert all(row["experiment_id"] not in (f"Exp{number:03d}", f"{number:03d}") for row in old)
    sha = subprocess.check_output(["git", "log", "-1", "--format=%H", "--",
                                   str(Path(__file__).with_name("voting_search.py"))], text=True).strip()
    row = dict.fromkeys(old[0], "")
    note = (f"seed42={best.cv_accuracy:.12f}, 5シード平均={best.mean_accuracy:.12f}, "
            f"seed SD={best.seed_sd:.12f}, 統合OOF LogLoss={best.log_loss:.12f}, "
            f"探索件数={stats['conditions']}, 実測={stats['seconds']:.3f}秒。"
            "同じ891件の既存OOFを探索・重み学習・採点に使用。独立評価はExp051。")
    row.update(experiment_id=f"Exp{number:03d}", date="2026-12-18", experiment_name=f"Soft Voting Exp{number:03d}",
               model="Soft Voting", parameters=json.dumps(dict(models=best.configuration, weights=json.loads(best.weights))),
               features="各学習済み候補のFold内前処理を継承", validation_accuracy=str(best.mean_accuracy),
               parent_experiment="Exp046" if number == 47 else f"Exp{number-1:03d}", status="completed",
               notes=note, git_commit=sha)
    with path.open("a", encoding="utf-8", newline="") as file:
        csv.DictWriter(file, fieldnames=list(row), lineterminator="\n").writerow(row)
    with path.open(encoding="utf-8", newline="") as file:
        assert list(csv.DictReader(file)) == old + [row]
    with (er.ROOT/"README.md").open("a", encoding="utf-8") as file:
        file.write(f"\n\n## Exp{number:03d} Soft Voting（2026-12-18）\n\n"
                   f"最良構成は `{best.configuration}`、正規化重みは `{best.weights}`。{note}\n\n"
                   f"実装SHA `{sha}`。実行は `.venv/Scripts/python.exe models/Stacking/voting_search.py {number}`。"
                   f"詳細は `analysis/exp{number:03d}_voting_*`。計測記録は `{json.dumps(stats)}`。\n")


if __name__ == "__main__":
    record(int(sys.argv[1]))
