"""既存評価と同じ分割で、候補の生存確率とその出所を確定する。"""
import json
import pickle
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_runner as er
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

OUT = er.OUTPUT
SEEDS = (42, 43, 44, 45, 46)
GROUPS = (("DT",), ("RF",), ("GB_A", "GB_B", "GB_C"),
          ("XGB_A", "XGB_B", "XGB_C", "XGB_D"),
          ("LGB_A", "LGB_C", "LGB_D"), ("CB_A", "CB_C", "CB_D", "CB_E"))
NAMES = sum(GROUPS, ())
REPRESENTATIVES = tuple(group[0] for group in GROUPS)


def read(name):
    return pd.read_csv(OUT / name, float_precision="round_trip")


def load_json(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def aligned(frame, train, labels, folds):
    """行順ではなくIDで照合し、元の学習データ順に復元する。"""
    frame = frame.set_index("PassengerId", verify_integrity=True)
    assert len(frame) == len(train)
    frame = frame.loc[train.PassengerId]
    np.testing.assert_array_equal(frame.actual, labels)
    np.testing.assert_array_equal(frame.fold, folds)
    probability = frame.probability.to_numpy(dtype=np.float64)
    assert np.isfinite(probability).all() and ((0 <= probability) & (probability <= 1)).all()
    np.testing.assert_array_equal(frame.prediction, probability > .5)
    return probability


def prepare_inputs():
    start = perf_counter()
    train, labels, original = er.data()
    fold_rows = []
    splits = []
    for seed in SEEDS:
        split = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(train, labels))
        assigned = np.zeros(len(train), dtype=int)
        for fold, (_, valid) in enumerate(split, 1):
            assigned[valid] = fold
        splits.append(split)
        fold_rows.append(assigned)
    assert all(np.array_equal(a, b) for pair, other in zip(splits[0], original) for a, b in zip(pair, other))

    sources = {
        **dict.fromkeys(("RF", "GB_A", "GB_B", *GROUPS[3]), "exp032_seed_stability_oof.csv"),
        **dict.fromkeys(GROUPS[4], "exp039_seed_stability_oof.csv"),
        **dict.fromkeys(GROUPS[5], "exp046_seed_stability_oof.csv"),
    }
    names = {"RF": "RF_Exp012", "GB_A": "GB_Exp026_A", "GB_B": "GB_Exp026_B"}
    tables = {name: read(name) for name in dict.fromkeys(sources.values())}
    references = read("exp016_references_oof.csv")
    gb = load_json("exp026_final_candidates.json")
    definitions = {
        "DT": {"source": "Exp006", "parameters": er.factory("DecisionTree").get_params()},
        "RF": {"source": "Exp012", "parameters": er.factory("RandomForest").get_params()},
        **{f"GB_{letter}": gb[letter] for letter in "ABC"},
    }
    for family, number in (("XGB", "032"), ("LGB", "039"), ("CB", "046")):
        catalog = load_json(f"exp{number}_final_candidates.json")["candidates"]
        definitions.update({name: catalog[name[-1]] for name in NAMES if name.startswith(family)})
    audit = []
    predictions = []
    new_models = OUT / "exp047_voting_models"
    new_models.mkdir(exist_ok=True)
    for name in NAMES:
        series = []
        for i, seed in enumerate(SEEDS):
            if name in sources:
                table = tables[sources[name]]
                frame = table[(table.model == names.get(name, name)) & (table.cv_seed == seed)]
                source = sources[name]
            elif seed == 42:
                frame = references[references.condition == "DT"] if name == "DT" else read("exp026_final_candidates_oof.csv").query("candidate == 'C'")
                source = "exp016_references_oof.csv" if name == "DT" else "exp026_final_candidates_oof.csv"
            else:
                source = f"exp047_voting_{name}_{seed}.csv"
                assert not (OUT / source).exists()
                rows = []
                for fold, (training, valid) in enumerate(splits[i], 1):
                    a, b, info = er.prepare(train.iloc[training], train.iloc[valid])
                    model = er.factory("DecisionTree") if name == "DT" else GradientBoostingClassifier(**gb["C"]["parameters"])
                    tick = perf_counter()
                    with threadpool_limits(limits=1):
                        model.fit(a, labels.iloc[training])
                        assert model.classes_.tolist() == [0, 1]
                        p = model.predict_proba(b)[:, 1]
                    with (new_models / f"{name}_{seed}_{fold}.pkl").open("xb") as file:
                        pickle.dump(dict(model=model, preprocessing=info, probability=p), file, protocol=5)
                    rows.append(pd.DataFrame(dict(PassengerId=train.iloc[valid].PassengerId, fold=fold,
                                                 actual=labels.iloc[valid], probability=p, prediction=p > .5)))
                    audit.append(dict(candidate=name, seed=seed, fold=fold, fit_and_predict_seconds=perf_counter()-tick))
                frame = pd.concat(rows)
                frame.to_csv(OUT / source, index=False)
            series.append(aligned(frame, train, labels, fold_rows[i]))
            print(name, seed, source, flush=True)
        predictions.append(np.concatenate(series))
    matrix = np.vstack(predictions)
    assert len({row.tobytes() for row in matrix}) == 16
    old = read("exp020_stacking_oof.csv").query("condition == 'soft_voting_5'")
    old_p = aligned(old, train, labels, fold_rows[0])
    old_models = ["RandomForest", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
    for fold, (_, valid) in enumerate(original, 1):
        probabilities = []
        for name in old_models:
            with (OUT / f"exp020_stacking/models/{name}_outer_refit_fold{fold}.pkl").open("rb") as file:
                payload = pickle.load(file)
            assert payload["model"].classes_.tolist() == [0, 1]
            probabilities.append(payload["valid_proba"])
        np.testing.assert_allclose(np.mean(probabilities, axis=0), old_p[valid], atol=1e-14, rtol=1e-14)
    def cv(p):
        correct = (p > .5) == labels.to_numpy()
        return np.mean([correct[fold_rows[0] == f].mean() for f in range(1, 6)])
    np.testing.assert_allclose([cv(matrix[1, :891]), cv(old_p)], [.8484652564183038, .8507061703596761], rtol=0, atol=1e-14)
    np.savez(OUT / "exp047_voting_inputs.npz", matrix=matrix, labels=labels.to_numpy(), folds=fold_rows,
             ids=train.PassengerId.to_numpy(), exp020=old_p)
    er.write_json(OUT / "exp047_voting_sources.json", dict(definitions=definitions, sources=sources,
                  reused_candidate_seed_blocks=72, generated_blocks=8, new_fits=len(audit), fits=audit,
                  wall_seconds=perf_counter()-start, classes=[0, 1], baseline_cv=[cv(matrix[1, :891]), cv(old_p)]))


if __name__ == "__main__":
    prepare_inputs()
