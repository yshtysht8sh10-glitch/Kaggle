"""学習済み葉出力を累積し、同じ診断段階を追加学習なしで評価する。

毎段階で同じ木を再走査する代わりに、葉への到達を一度だけ計算する。
正式な最終予測は従来のpredict_probaを使用し、変更しない。
"""
import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss


def staged_curves(model,a,b,ya,yb,nodes):
    total=model.booster_.num_trees()
    assert model.get_params()["boosting_type"]=="gbdt" and model.get_params()["objective"]=="binary"
    mappings=[{} for _ in range(total)]
    for node in nodes:
        if node["is_leaf"]:mappings[node["tree"]][node["node"]]=node["leaf_output"]
    def cumulative(frame):
        indices=np.asarray(model.booster_.predict(frame,pred_leaf=True,num_threads=1)).reshape(len(frame),total).astype(int)
        values=np.empty((len(frame),total),dtype=np.float64)
        for i,mapping in enumerate(mappings):
            lookup=np.array([mapping[j] for j in range(len(mapping))],dtype=np.float64)
            values[:,i]=lookup[indices[:,i]]
        return np.cumsum(values,axis=1)
    aa,bb=cumulative(a),cumulative(b)
    # 既存binary/sigmoid=1設定。初期スコアは第1木の葉出力に含まれる。
    np.testing.assert_allclose(expit(bb[:,-1]),model.predict_proba(b)[:,1],atol=1e-14,rtol=1e-14)
    np.testing.assert_allclose(expit(aa[:,-1]),model.predict_proba(a)[:,1],atol=1e-14,rtol=1e-14)
    np.testing.assert_array_equal(expit(bb[:,-1])>.5,model.predict(b))
    rows=[]
    for n in sorted(set([1,total]+list(range(10,total+1,10)))):
        pa,pb=expit(aa[:,n-1]),expit(bb[:,n-1])
        rows.append(dict(iteration=n,train_accuracy=np.mean(np.asarray(ya)==(pa>.5)),validation_accuracy=np.mean(np.asarray(yb)==(pb>.5)),
                         train_log_loss=log_loss(ya,pa,labels=[0,1]),validation_log_loss=log_loss(yb,pb,labels=[0,1])))
    return rows
