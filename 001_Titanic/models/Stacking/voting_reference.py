"""旧Exp020の等重み投票を既存設定で別分割にも拡張する。"""
import pickle
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from voting_inputs import OUT, GROUPS, NAMES, SEEDS, er, load_json


def run():
    start = perf_counter()
    train, labels, _ = er.data()
    source = load_json("exp047_voting_sources.json")["definitions"]
    saved = load_json("exp020_stacking_parameters.json")
    with np.load(OUT/"exp047_voting_inputs.npz") as data:
        matrix, folds, old = data["matrix"], data["folds"], data["exp020"]
    folder = OUT/"exp050_voting_reference_models"
    folder.mkdir(exist_ok=False)
    family_index = {"RandomForest": 1, "GradientBoosting": 2, "XGBoost": 3, "LightGBM": 4, "CatBoost": 5}
    combined = [old]
    audit = []
    with threadpool_limits(limits=1):
        for index, seed in enumerate(SEEDS[1:], 1):
            components = np.zeros((5, len(train)))
            for fold in range(1, 6):
                valid = np.flatnonzero(folds[index] == fold)
                training = np.flatnonzero(folds[index] != fold)
                a, b, info = er.prepare(train.iloc[training], train.iloc[valid])
                for col, name in enumerate(saved["base_models"]):
                    expected = saved["parameters_by_fold"][f"outer{fold}_refit_{name}"]["specified"]
                    model = er.factory(name)
                    assert er.clean(model.get_params()) == expected
                    match = next((candidate for candidate in GROUPS[family_index[name]]
                                  if source[candidate].get("parameters") == expected and name != "CatBoost"), None)
                    tick = perf_counter()
                    if match is not None:
                        p = matrix[NAMES.index(match)].reshape(5, -1)[index, valid]
                    else:
                        model.fit(a, labels.iloc[training])
                        assert model.classes_.tolist() == [0, 1]
                        options = {"thread_count": 1} if name == "CatBoost" else {}
                        p = model.predict_proba(b, **options)[:, 1]
                        path = folder/f"{name}_{seed}_{fold}.pkl"
                        with path.open("xb") as file:
                            pickle.dump(dict(model=model, preprocessing=info, probability=p), file, protocol=5)
                        with path.open("rb") as file:
                            restored = pickle.load(file)["model"]
                        np.testing.assert_array_equal(restored.predict_proba(b, **options)[:, 1], p)
                    components[col, valid] = p
                    audit.append(dict(model=name, seed=seed, fold=fold, reuse=match, seconds=perf_counter()-tick))
            assert np.isfinite(components).all() and ((0 <= components) & (components <= 1)).all()
            combined.append(components.T.mean(axis=1))
            pd.DataFrame(components.T, columns=saved["base_models"]).assign(PassengerId=train.PassengerId, fold=folds[index]).to_csv(
                OUT/f"exp050_voting_exp020_components_{seed}.csv", index=False)
            print(f"Exp020 reference seed {seed} verified", flush=True)
    np.save(OUT/"exp050_voting_exp020_reference.npy", np.vstack(combined))
    er.write_json(OUT/"exp050_voting_reference_timing.json", dict(wall_seconds=perf_counter()-start,
                  additional_fits=sum(x["reuse"] is None for x in audit), reused_folds=sum(x["reuse"] is not None for x in audit),
                  source="Exp020 saved outer refit parameter definitions; no stacking or inner fits", records=audit))


if __name__ == "__main__":
    run()
