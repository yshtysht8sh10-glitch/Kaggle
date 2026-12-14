"""保存済みノードから分布図・上限制約・代表木を確認する。追加fitは行わない。"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from time import perf_counter
import optimization_runner as r


def draw_nodes(n,record_time=True):
    started=perf_counter()
    name=r.prefix(n);s=r.read(f"{name}_summary.csv").sort_values("order")
    best_condition=r.select(s)[1].condition
    samples=[];outputs=[];hessians=[];gains=[];stats=[]
    for row in s.itertuples():
        nodes=pd.concat([pd.read_csv(r.er.OUTPUT/name/f"{row.condition}_fold{fold}_nodes.csv",float_precision="round_trip") for fold in range(1,6)])
        leaves=nodes[nodes.is_leaf];splits=nodes[~nodes.is_leaf]
        samples.append(leaves.sample_count.dropna().to_numpy());outputs.append(leaves.leaf_output.abs().to_numpy())
        hessians.append(leaves.hessian_sum.dropna().to_numpy());gains.append(splits.gain.dropna().to_numpy())
        for metric,values in [("leaf_samples",samples[-1]),("absolute_leaf_output",outputs[-1]),("leaf_hessian",hessians[-1]),("split_gain",gains[-1])]:
            stats.append(dict(condition=row.condition,metric=metric,count=len(values),minimum=np.min(values) if len(values) else np.nan,
                median=np.median(values) if len(values) else np.nan,maximum=np.max(values) if len(values) else np.nan))
    pd.DataFrame(stats).to_csv(r.er.OUTPUT/f"{name}_node_distribution.csv",index=False)
    fig,axes=plt.subplots(1,4,figsize=(20,6))
    for ax,values,label in zip(axes,[samples,outputs,hessians,gains],["Leaf headcount (approximate constraint)","Absolute leaf output","Leaf weight (Hessian sum when available)","Split gain"]):
        ax.boxplot(values,showfliers=False,tick_labels=s.condition);ax.tick_params(axis="x",rotation=90);ax.set(ylabel=label,title=f"Exp{n}")
    r.er.save(fig,f"{name}_node_distribution")
    if n==37:
        leaf=r.read(f"{name}_leaf_diagnostics.csv").groupby("condition").mean(numeric_only=True)
        merged=s.merge(leaf,on="condition")
        for metric in ["zero_leaf_fraction","leaf_abs_max","leaf_abs_mean"]:
            r.heatmap(merged,"reg_alpha","reg_lambda",metric,f"L1/L2: {metric}",f"{name}_{metric}_heatmap")
    trees=r.read(f"{name}_structure.csv")
    if n==34:
        fig,ax=plt.subplots(figsize=(9,6))
        for cid,f in trees.groupby("condition"):ax.scatter(f.leaves,f.depth,s=8,alpha=.2,label=cid)
        ax.set(xlabel="Actual leaves",ylabel="Actual depth",title="Leaf-wise: leaves do not uniquely determine depth")
        r.er.save(fig,f"{name}_leaves_depth")
        # graphviz不要の自作配置。全ノードの条件・人数・葉出力を表示する。
        checkpoints=json.loads((r.er.OUTPUT/name/"checkpoints.json").read_text(encoding="utf-8"))
        for cid in list(dict.fromkeys([best_condition,s.iloc[-1].condition])):
            entry=next(x for x in checkpoints if x["condition"]==cid)
            model=r.load(entry["paths"]["1"])["model"];tree=model.booster_.dump_model()["tree_info"][0]["tree_structure"]
            fig,ax=plt.subplots(figsize=(20,12));leaf_counter=[0]
            def positions(node,depth=0):
                if "split_index" not in node:
                    x=leaf_counter[0];leaf_counter[0]+=1
                    ax.text(x,-depth,f"leaf={node['leaf_value']:.3g}\nn={node.get('leaf_count','NA')}",ha="center",fontsize=7,bbox=dict(boxstyle="round",fc="#d9ead3"));return x
                left=positions(node["left_child"],depth+1);right=positions(node["right_child"],depth+1);x=(left+right)/2
                for child in [left,right]:ax.plot([x,child],[-depth,-depth-1],color="gray")
                ax.text(x,-depth,f"{r.er.BASE[node['split_feature']]} <= {node['threshold']}\ngain={node['split_gain']:.3g}, n={node.get('internal_count','NA')}",ha="center",fontsize=7,bbox=dict(boxstyle="round",fc="#cfe2f3"));return x
            positions(tree);ax.axis("off");ax.set_title(f"{name}/{cid} Fold1 tree0 (actual trained structure)");r.er.save(fig,f"{name}_{cid}_representative_tree")
        xgb=r.read("exp031_xgboost_structure.csv");xgb=xgb[xgb.condition=="c003"]
        fig,ax=plt.subplots(figsize=(9,6));best=trees[trees.condition==best_condition]
        ax.scatter(best.leaves,best.depth,alpha=.2,label="LGB best");ax.scatter(xgb.leaves,xgb.depth,alpha=.2,label="XGB candidateA")
        ax.set(xlabel="Actual leaves",ylabel="Actual depth",title="Leaf-wise / depth-wise under different selected settings");ax.legend();r.er.save(fig,f"{name}_xgb_structure_comparison")
    if not record_time:return
    timing_path=r.er.OUTPUT/f"{name}_timing.json"
    timing=json.loads(timing_path.read_text(encoding="utf-8"));seconds=perf_counter()-started
    timing["supplementary_diagnostic_seconds"]=seconds;timing["wall_seconds"]+=seconds
    timing.setdefault("profile_seconds",{})["supplementary_node_plots"]=seconds
    r.er.write_json(timing_path,timing)
