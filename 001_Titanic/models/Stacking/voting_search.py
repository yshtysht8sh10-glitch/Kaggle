"""OOF上で構成と重みを比較する。独立評価はExp051の対象。"""
import itertools
import json
import math
import sys
from time import perf_counter

from voting_inputs import OUT, NAMES, GROUPS, REPRESENTATIVES, SEEDS, er, read
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits


def configurations():
    return [tuple(x for x in row if x) for row in itertools.product(*[(None, *g) for g in GROUPS])
            if sum(x is not None for x in row) >= 2]


def integer_weights(size):
    """1以外の最大公約数を持つ組を除くと、比例クラスの代表だけが残る。"""
    return np.array([w for w in itertools.product(range(1, 6), repeat=size) if math.gcd(*w) == 1])


class Evaluation:
    def __init__(self):
        with np.load(OUT / "exp047_voting_inputs.npz") as data:
            self.matrix = data["matrix"]
            self.labels = data["labels"].astype(bool)
            self.folds = data["folds"]
            self.ids = data["ids"]
            self.old = data["exp020"]
        self.truth = np.tile(self.labels, len(SEEDS))
        # 各列は一つのFoldの平均を計算するためのマスク。
        masks = np.stack([np.concatenate([self.folds[i] == f if i == s else np.zeros(len(self.ids), bool)
                                         for i in range(5)]) for s in range(5) for f in range(1, 6)], axis=1)
        self.fold_masks = masks.astype(float)
        self.fold_sizes = masks.sum(axis=0)
        self.fold_scale = int(np.lcm.reduce(self.fold_sizes))

    def components(self, names):
        return self.matrix[[NAMES.index(name) for name in names]]

    def blend(self, names, weights, raw_weights=None):
        parts = self.components(names)
        factors = weights if raw_weights is None else raw_weights
        probabilities = np.einsum("ij,jk->ik", factors, parts, optimize=False)
        if raw_weights is not None:
            probabilities /= raw_weights.sum(axis=1, keepdims=True)
        # 等重みはExp020と同じmeanを使い、0.5の判定を一致させる。
        equal = np.all(weights == weights[:, :1], axis=1)
        probabilities[equal] = parts.mean(axis=0)
        return probabilities

    def metrics(self, probabilities):
        prediction = probabilities > .5
        correct = prediction == self.truth
        # 先に整数件数を加算し、加算順による同点の崩れを避ける。
        counts = (correct @ self.fold_masks).astype(np.int64)
        fold = (counts / self.fold_sizes).reshape(-1, 5, 5)
        scaled = (counts * (self.fold_scale // self.fold_sizes)).reshape(-1, 5, 5).sum(axis=2)
        denominator = 5*self.fold_scale
        totals = scaled.sum(axis=1)
        seed = scaled / denominator
        # 整数の分散分子を使い、Foldやseedの並びで同率条件の順序が変わらないようにする。
        spread = 5*(scaled**2).sum(axis=1)-totals**2
        p = np.clip(probabilities, np.finfo(float).eps, 1-np.finfo(float).eps)
        loss = -np.where(self.truth, np.log(p), np.log1p(-p)).mean(axis=1)
        tp = (prediction & self.truth).sum(axis=1)
        pred_pos = prediction.sum(axis=1)
        npos = self.truth.sum()
        ranks = rankdata(probabilities, method="average", axis=1)
        auc = (ranks[:, self.truth].sum(axis=1)-npos*(npos+1)/2)/(npos*(len(self.truth)-npos))
        return dict(cv_accuracy=seed[:, 0], mean_accuracy=totals/(5*denominator),
                    seed_sd=np.sqrt(spread)/(5*denominator),
                    fold_sd=fold[:, 0].std(axis=1), all_fold_sd=fold.reshape(-1, 25).std(axis=1),
                    min_accuracy=seed.min(axis=1), max_accuracy=seed.max(axis=1), log_loss=loss,
                    roc_auc=auc, precision=tp/np.maximum(pred_pos, 1), recall=tp/npos,
                    f1=2*tp/(npos+pred_pos),
                    seed_accuracy=list(map(json.dumps, seed.tolist())), fold_accuracy=list(map(json.dumps, fold.tolist())))

    def evaluate(self, names, weights, raw_weights=None):
        start = perf_counter()
        probabilities = self.blend(names, weights, raw_weights)
        result = pd.DataFrame(self.metrics(probabilities))
        result["configuration"] = "+".join(names)
        result["model_count"] = (weights > 0).sum(axis=1)
        result["weights"] = list(map(json.dumps, weights.tolist()))
        if raw_weights is not None:
            result["integer_weights"] = list(map(json.dumps, raw_weights.tolist()))
        result["seconds_per_condition_in_batch"] = (perf_counter()-start)/len(weights)
        return result


def ranked(frame):
    return frame.sort_values(["mean_accuracy", "seed_sd", "log_loss", "model_count", "configuration", "weights"],
                             ascending=[False, True, True, True, True, True], kind="stable").reset_index(drop=True)


def equal(evaluation, configs):
    return pd.concat([evaluation.evaluate(names, np.full((1, len(names)), 1/len(names))) for names in configs],
                     ignore_index=True)


def optimize(evaluation, names, first, method):
    parts = evaluation.components(names)
    signed = np.where(evaluation.truth, parts, 1-parts)
    eps = np.finfo(float).eps

    def loss(w):
        return -np.log(np.maximum(w @ signed, eps)).mean()

    def gradient(w):
        p = w @ signed
        return -(signed[:, p > eps] / p[p > eps]).sum(axis=1)/len(p)

    start = perf_counter()
    result = minimize(loss, first, jac=gradient, method="SLSQP", bounds=[(0, 1)]*len(names),
                      constraints=[dict(type="eq", fun=lambda w: w.sum()-1, jac=lambda w: np.ones_like(w))],
                      options=dict(maxiter=500, ftol=1e-12))
    assert abs(result.x.sum()-1) <= 1e-9 and np.min(result.x) >= -1e-10
    weights = np.where(result.x < 1e-10, 0, result.x)
    weights /= weights.sum()
    assert loss(weights) <= loss(first)+1e-10
    frame = evaluation.evaluate(names, weights[None, :])
    frame["initialization"] = method
    frame["initial_weights"] = json.dumps(first.tolist())
    frame["initial_log_loss"] = loss(first)
    frame["final_objective"] = loss(weights)
    frame["iterations"] = result.nit
    frame["evaluations"] = result.nfev
    frame["converged"] = result.success
    frame["message"] = result.message
    frame["zero_models"] = "+".join(name for name, weight in zip(names, weights) if weight == 0)
    frame["optimizer_seconds"] = perf_counter()-start
    return frame


def run(number):
    start = perf_counter()
    evaluation = Evaluation()
    configs = configurations()
    basic = set(names for size in range(2, 7) for names in itertools.combinations(REPRESENTATIVES, size))
    assert len(configs) == len(set(configs)) == 1583 and len(basic) == 57
    stats = {}
    with threadpool_limits(limits=1):
        if number == 47:
            frame = equal(evaluation, sorted(basic))
            weights = integer_weights(6)[:1000]
            tick = perf_counter()
            evaluation.evaluate(REPRESENTATIVES, weights/weights.sum(axis=1, keepdims=True), weights)
            seconds = perf_counter()-tick
            stats.update(benchmark_count=1000, benchmark_seconds=seconds, upper_estimated_seconds=468750*seconds/1000)
            assert stats["upper_estimated_seconds"] <= 1800, "探索上限の見積もりが30分を超えたため、範囲を変更せず停止"
        elif number == 48:
            frame = pd.concat([read("exp047_voting_results.csv"), equal(evaluation, [c for c in configs if c not in basic])])
            stats.update(reused=57, new_evaluations=1526)
            assert set(frame.configuration) == {"+".join(c) for c in configs} and len(frame) == 1583
        else:
            top = ranked(read("exp048_voting_results.csv")).head(30)
            frames = []
            if number == 49:
                raw_count = 0
                for config in top.configuration:
                    names = tuple(config.split("+"))
                    raw_count += 5**len(names)
                    candidates = integer_weights(len(names))
                    for raw in np.array_split(candidates, math.ceil(len(candidates)/128)):
                        frames.append(evaluation.evaluate(names, raw/raw.sum(axis=1, keepdims=True), raw))
                    print(config, len(candidates), flush=True)
                frame = pd.concat(frames, ignore_index=True)
                stats.update(raw_count=raw_count, proportional_duplicates=raw_count-len(frame))
            else:
                winners = ranked(read("exp049_voting_results.csv")).drop_duplicates("configuration").set_index("configuration")
                for config in top.configuration:
                    names = tuple(config.split("+"))
                    starts = [np.full(len(names), 1/len(names)), np.array(json.loads(winners.loc[config, "weights"]))]
                    for label, first in zip(("equal", "integer"), starts):
                        frames.append(optimize(evaluation, names, first, label))
                frame = pd.concat(frames, ignore_index=True)
                stats.update(converged=int(frame.converged.sum()), starts=len(frame))
    frame = ranked(frame)
    frame.to_csv(OUT / f"exp{number:03d}_voting_results.csv", index=False)
    frame.head(10).to_csv(OUT / f"exp{number:03d}_voting_top10.csv", index=False)
    stats.update(conditions=len(frame), seconds=perf_counter()-start)
    er.write_json(OUT / f"exp{number:03d}_voting_timing.json", stats)
    print(number, stats, frame.iloc[0].to_dict(), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
