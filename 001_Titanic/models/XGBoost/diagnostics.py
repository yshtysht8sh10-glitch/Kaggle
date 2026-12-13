"""保存済みのノード情報だけで、正則化・gain・coverの分布を追加可視化する。"""
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optimization_runner as r


def draw_nodes(number):
    name=r.prefix(number)
    summary=r.read(f"{name}_summary.csv").sort_values("order")
    leaf_data=[];gains=[];covers=[];checks=[];quantiles=[]
    for row in summary.itertuples():
        frames=[pd.read_csv(r.er.OUTPUT/name/f"{row.condition}_fold{fold}_nodes.csv",float_precision="round_trip") for fold in range(1,6)]
        nodes=pd.concat(frames,ignore_index=True)
        leaves=nodes[nodes.is_leaf]
        splits=nodes[~nodes.is_leaf]
        leaf_data.append(np.abs(leaves.leaf_output.to_numpy()))
        gains.append(splits.gain.to_numpy())
        covers.append(leaves.cover.to_numpy())
        for metric,values in [("absolute_leaf_output",leaf_data[-1]),("split_gain",gains[-1]),("leaf_cover_hessian",covers[-1])]:
            quantiles.append(dict(condition=row.condition,metric=metric,count=len(values),minimum=np.min(values) if len(values) else np.nan,
                                  q25=np.quantile(values,.25) if len(values) else np.nan,median=np.median(values) if len(values) else np.nan,
                                  q75=np.quantile(values,.75) if len(values) else np.nan,maximum=np.max(values) if len(values) else np.nan))
        # 実際に分岐で利用された列数は候補数以下。未使用候補を逆推定しない。
        candidates=max(1,math.floor(row.colsample_bytree*len(r.er.BASE)))
        for fold,frame in enumerate(frames,1):
            for tree,part in frame.groupby("tree"):
                used=part[~part.is_leaf].feature.nunique()
                assert used<=candidates
                checks.append(dict(condition=row.condition,fold=fold,tree=tree,
                                   effective_tree_candidate_count=candidates,observed_used_feature_count=used,status="PASS"))
    pd.DataFrame(quantiles).to_csv(r.er.OUTPUT/f"{name}_node_distribution.csv",index=False)
    pd.DataFrame(checks).to_csv(r.er.OUTPUT/f"{name}_effective_feature_checks.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(18,6))
    for ax,values,label in zip(axes,[leaf_data,gains,covers],["Absolute leaf output (learning rate included)","Split gain","Leaf cover (Hessian sum, not headcount)"]):
        ax.boxplot(values,showfliers=False,tick_labels=summary.condition)
        ax.tick_params(axis="x",rotation=90);ax.set(ylabel=label,xlabel="Predefined condition",title=f"Exp{number}: all trees / Folds")
    r.er.save(fig,f"{name}_node_distribution")
