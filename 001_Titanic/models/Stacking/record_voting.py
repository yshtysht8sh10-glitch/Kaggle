"""検証後の実装SHAと探索結果を実験台帳へ追記する。"""
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

from voting_inputs import OUT, er, read, load_json


def record(number, refresh=False):
    stats = load_json(f"exp{number:03d}_voting_timing.json")
    best = read(f"exp{number:03d}_voting_top10.csv").iloc[0]
    path = er.ROOT / "experiments.csv"
    with path.open(encoding="utf-8", newline="") as file:
        old = list(csv.DictReader(file))
    target = f"Exp{number:03d}"
    matches = [i for i, item in enumerate(old) if item["experiment_id"] == target]
    assert len(matches) == int(refresh)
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
    encoded = io.StringIO()
    csv.DictWriter(encoded, fieldnames=list(row), lineterminator="\n").writerow(row)
    if refresh:
        with path.open(encoding="utf-8", newline="") as file:
            lines = file.readlines()
        indices = [i for i, line in enumerate(lines) if line.startswith(target+",")]
        assert len(indices) == 1
        lines[indices[0]] = encoded.getvalue()
        with path.open("w", encoding="utf-8", newline="") as file:
            file.writelines(lines)
        old[matches[0]] = row
    else:
        with path.open("a", encoding="utf-8", newline="") as file:
            file.write(encoded.getvalue())
        old.append(row)
    with path.open(encoding="utf-8", newline="") as file:
        assert list(csv.DictReader(file)) == old
    heading = f"## Exp{number:03d} Soft Voting（2026-12-18）"
    section = (f"{heading}\n\n最良構成は `{best.configuration}`、正規化重みは `{best.weights}`。{note}\n\n"
               f"実装SHA `{sha}`。実行は `.venv/Scripts/python.exe models/Stacking/voting_search.py {number}`。"
               f"詳細は `analysis/exp{number:03d}_voting_*`。計測記録は `{json.dumps(stats)}`。\n")
    readme = er.ROOT / "README.md"
    if refresh:
        with readme.open(encoding="utf-8", newline="") as file:
            contents = file.read()
        before, found, tail = contents.partition(heading)
        assert found
        _, next_heading, rest = tail.partition("\n## ")
        with readme.open("w", encoding="utf-8", newline="") as file:
            file.write(before + section + next_heading + rest)
    else:
        with readme.open("a", encoding="utf-8") as file:
            file.write("\n\n"+section)


if __name__ == "__main__":
    record(int(sys.argv[1]), refresh="--refresh" in sys.argv)
