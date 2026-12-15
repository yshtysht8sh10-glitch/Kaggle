"""全条件・最終候補・制約を、Owner向け詳細/短縮報告とREADMEへまとめる。"""
import json,subprocess
import numpy as np
import pandas as pd
import optimization_runner as r

def table(f,columns=None):
    if columns:f=f[[c for c in columns if c in f]]
    def text(v):return f'{v:.9g}' if isinstance(v,(float,np.floating)) else str(v).replace('|','/')
    return '|'+ '|'.join(f.columns)+'|\n|'+'|'.join(['---']*len(f.columns))+'|\n'+'\n'.join('|'+ '|'.join(text(v) for v in row)+'|' for row in f.itertuples(index=False,name=None))

def manifest():
    rows=[]
    for n in range(40,47):
        branch=f'titanic/catboost/exp{n:03d}-{ {40:"learning-rate-iterations",41:"depth",42:"l2-leaf-reg",43:"random-strength",44:"bootstrap-sampling",45:"categorical-features",46:"grid-search"}[n]}'
        try:
            local=subprocess.check_output(['git','rev-parse',branch],text=True).strip()
            remote=subprocess.check_output(['git','ls-remote','origin',f'refs/heads/{branch}'],text=True).split()[0]
            code=subprocess.check_output(['git','log','-1','--format=%H',branch,'--',f'001_Titanic/models/CatBoost/experiment_{r.FILES[n]}.py'],text=True).strip()
            rows.append(dict(experiment=n,branch=branch,implementation_sha=code,record_sha=local,remote_sha=remote,match=local==remote))
        except (subprocess.CalledProcessError,IndexError):rows.append(dict(experiment=n,branch=branch,status='not_pushed_yet'))
    r.er.write_json(r.OUT/'exp046_git_manifest.json',rows);return rows

def interpretations():
    parts=[]
    for n,param in [(40,'iterations/learning_rate'),(41,'depth'),(42,'l2_leaf_reg'),(43,'random_strength'),(44,'bootstrap_type'),(45,'variant'),(46,'combinations')]:
        path=r.OUT/f'{r.prefix(n)}_summary.csv'
        if not path.exists():continue
        f=r.read(path.name);best=f.iloc[0]
        parts.append(f"Exp{n} {param}: 最良{best.condition}、CV{best.mean_validation_accuracy*100:.4f}%、学習{best.mean_train_accuracy*100:.4f}%、SD{best.std_validation_accuracy*100:.4f}pt、差{best.accuracy_gap*100:.4f}pt、OOF LogLoss{best.oof_log_loss:.8f}。数値6特徴量のExp019最良との差{(best.mean_validation_accuracy-.8462117883372041)*100:+.4f}pt。")
    parts += ['iterationsと学習率は補正の回数と強さを別々に調整する。主実験の最終木数だけが正式比較で、段階別の最高Accuracyは診断に限定した。',
        '対称木は各深さで共通の分岐を用い、各木の葉数は2^実深さ、完全木のノード数は2L−1としてJSONで確認した。木の深さを増やすことがCV改善を保証するものではない。',
        'L2制約の葉出力の変化はleaf_abs_mean/leaf_abs_max/zero_leaf_fractionと全葉CSVに記録した。ゼロ葉は未使用の対称木葉なども含み、L2によるスパース化とは解釈しない。random_strengthは分割スコアの乱数強度で、モデルseed42を変える実験ではない。',
        'Bayesianは重みのランダム化、Bernoulli/MVSはサンプリング条件、Noはbootstrapなし。Bayesianにsubsample、他方式にbagging_temperatureを混在させていない。MVS固有の暗黙設定はget_all_paramsと保存モデルJSONに記録し、公開されない自動値は未取得とする。',
        'カテゴリCTRはfitに渡したFold学習側データから計算される。Plain/Ordered Boostingと、カテゴリ統計の内部順序処理は別の設定である。one_hot_max_sizeはネイティブ内部処理の閾値で、外部OneHotEncoderと完全に同じ実装ではない。',
        '候補EはSexだけをネイティブカテゴリとして扱う構成で、新しい元情報を追加したモデルではない。候補DのHはEmbarked・Title・CabinDeck・TicketPrefixを追加する。基本9比較では新規列の追加によるAccuracy向上は確認できなかったが、HのOOF LogLossは最良だった。',
        'TitleはExp007と同じ敬称抽出（置換・統合なし、欠損/解析失敗Unknown）。CabinDeckは先頭客室トークンの先頭英字、欠損Unknown。TicketPrefixはExp015の正規化とFold学習頻度10未満Rare、未知Rare。EmbarkedはS/C/Q/Unknown。HとIは同じカテゴリ元情報を使い、IではPclassもSexも外部OHEした。',
        'PredictionValuesChange重要度は因果効果ではない。カテゴリの内部CTRを元入力特徴量へ帰属した重要度であり、他モデルの不純度/gain重要度と直接同じ尺度で比較しない。',
        '追加CVの分割seedとモデル乱数seedを区別した。全て同じ891件であり、既に参照した分割の反復利用とモデル選択バイアスが残る。未知性能改善や統計的有意差は確認していない。']
    return parts

def report(append=False):
    data=json.loads((r.OUT/'exp046_final_candidates.json').read_text(encoding='utf-8'));candidates=data['candidates'];s=r.state()
    code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    parts=['# Exp040〜046 CatBoost最適化・結果報告（2026-12-15）',
        '全891件、Stratified5Fold/shuffle/CVseed42、モデルrandom_seed42、ddof0、CPU/thread_count1、early stoppingなし、use_best_model=False。既存venv・ライブラリを維持。test.csv不使用。現行採用Exp012 RandomForest/Public0.77751を維持。']
    overview=[]
    for n in range(40,47):
        path=r.OUT/f'{r.prefix(n)}_summary.csv'
        if not path.exists():parts.append(f'Exp{n}未完了・全条件表未生成。');continue
        f=r.read(path.name);best=f.iloc[0]
        status='partially_completed' if n==46 and json.loads((r.OUT/'exp046_time_plan.json').read_text(encoding='utf-8'))['skipped'] else 'completed'
        overview.append(dict(experiment=n,status=status,conditions=len(f),CV=best.mean_validation_accuracy,train=best.mean_train_accuracy,SD=best.std_validation_accuracy,gap=best.accuracy_gap))
        columns=['condition','variant','iterations','learning_rate','depth','l2_leaf_reg','random_strength','bootstrap_type','bagging_temperature','subsample','boosting_type','one_hot_max_size','mean_train_accuracy','mean_validation_accuracy','std_validation_accuracy','accuracy_gap','total_nodes','oof_log_loss','mean_fit_seconds']
        parts += [f'## Exp{n} 全有効条件（元の丸め前値で順位決定）',table(f,columns),'最良全指定設定：`'+best.config_key+'`','上位10：'+', '.join(f.head(10).condition)]
    parts.insert(2,table(pd.DataFrame(overview)))
    parts+=['## 実測結果の解釈']+interpretations()
    achieved=max(x['CV'] for x in overview)
    parts.append(f'最高CVは{achieved*100:.4f}%で、Exp019最良からの改善幅は{(achieved-.8462117883372041)*100:+.4f}ポイント。85%突破には至っていない。CV向上へ寄与したと判断できる単独パラメータはない。一方、最良同率内の木数・深さ・サンプリングの組み合わせにより構造を簡略化できた。簡略化は未知性能の向上を証明しない。')
    for filename,title in [('exp045_catboost_features_summary.csv','Exp045基本9構成'),('exp045_catboost_category_modes_summary.csv','Plain/Ordered・one_hot_max_size比較')]:
        f=r.read(filename);parts += ['## '+title,table(f,['condition','variant','boosting_type','one_hot_max_size','mean_validation_accuracy','std_validation_accuracy','oof_log_loss','mean_fit_seconds','mean_model_bytes'])]
    parts+=['## 候補A〜E（追加CVの前に固定）','重複：'+json.dumps(data['aliases'])]
    for label,c in candidates.items():
        m=c['metrics'];parts += [f"候補{label}：Exp{int(m['experiment_number'])}/{m['condition']}。CV {m['mean_validation_accuracy']*100:.4f}%、学習 {m['mean_train_accuracy']*100:.4f}%、SD {m['std_validation_accuracy']*100:.4f}pt、gap {m['accuracy_gap']*100:.4f}pt、OOF LogLoss {m['oof_log_loss']:.9f}、総ノード{m['total_nodes']}、総葉{m['total_leaves']}、木{m['total_actual_trees']}/5Fold、モデルサイズ平均{m['mean_model_bytes']:.1f}bytes、学習合計{m['total_fit_seconds']:.3f}s。実装SHA={m['implementation_sha']}。",'全指定設定：`'+r.key(c['specified_by_fold'])+'`','全5Fold実効設定：`'+r.key(c['effective_by_fold'])+'`']
    best=candidates['A']['metrics']['mean_validation_accuracy']
    parts += ['## 既存固定CVとの差（ポイント）',table(pd.DataFrame([dict(reference=name,CV=v,CB_A_minus_reference_points=(best-v)*100) for name,v in [('CatBoost Exp019',.8462117883372041),('DecisionTree',.8406132697256921),('RF Exp012',.8484652564183038),('GB Exp026',.8529470843010483),('XGB',.8484652564183041),('LGB',.8529596384407758),('SoftVoting',.8507061703596761)]])),
        '## 追加CV分割検証',table(r.read('exp046_seed_stability_by_seed.csv')),table(r.read('exp046_seed_stability_comparison_summary.csv')),
        '## OOF補完性（ID・Fold・正解を照合）',table(r.read('exp046_complementarity.csv')),
        '## 計算量・問題・未実行条件',json.dumps(s,ensure_ascii=False,indent=2),
        '実fitには設定JSONのfloat32表示の最終桁照合で保存前に止まった1fit（500木）を含む。指定get_paramsは完全一致。表示値のfloat32変換後照合のみ既存atol=rtol=1e-14を使用し、予測許容幅は変更していない。回帰・単体・独立再予測の追加fitは0。モデルサイズはpickle protocol5無圧縮モデル単体、前処理を除く。単回の時間差を過大解釈しない。']
    plan=json.loads((r.OUT/'exp046_time_plan.json').read_text(encoding='utf-8'));parts.append('時間管理・縮小範囲：'+json.dumps(plan,ensure_ascii=False,indent=2))
    parts += ['## 時間の定義と計測上の制約','元のpredict_secondsは学習側＋検証側のpredict_proba合計で、Exp019の検証側だけの時間とは直接比較できない。継承したenvironmentヘッダーの説明が合っていなかったため、元モデル/CSVを保持し、全保存モデルの検証側のみの再計測をexp046_validation_inference_timings.csvに追加した。定義の優先訂正はexp046_timing_definitions.json。記録実測秒はCV本体・前処理・I/O・診断曲線であり、単独QA・Git・報告・コード作成時間を含まない。初期の一部描画・QA時間は個別未計測。全作業の厳密な総時間としては扱わない。',
        '## 品質確認','Exp019の100/.1、300/.05、500/.03は新規学習と全5Foldの設定・予測確率・葉出力・木構造が完全一致。自動学習率は独立した既存参照として扱う。各段階で前段階の最良条件を実効設定・OOFで再現。全保存モデル独立再予測、CSV再集計、CatBoost JSONと木・葉出力照合、未知カテゴリ、Fold内中央値・Rare/OHE、既存成果物SHA256保護を確認。7新規ユニットテスト+6既存runner回帰テスト（追加fit0）。主実験745モデルの独立検証はハッシュを固定して再利用し、追加CVモデルだけを追加検証した。CatBoostの総ノードは空の対称木葉を含む完全木表現であり、他方式の実ノード数と同じ計算コストとは扱わない。',
        '## 成果物・変更ファイル','models/CatBoost配下の新規実験スクリプト、共通optimization_runner、finalize_optimization、verify_results、protect_artifacts、test_optimization、report_results。既存main.py/experiment_baseline.pyおよび他モデルの既存コードは変更しない。analysis/exp040_catboost_*〜exp046_catboost_*、各モデルpickle/JSON/葉出力、全OOF、全指定/実効設定、前処理、段階別曲線、重要度、検証結果、時間記録、exp046_final_candidates*、exp046_seed_stability_*、exp046_complementarity*を保存。Git除外を維持。',
        '## Git管理',table(pd.DataFrame(manifest())),
        '## 完全版Soft Votingに向けた推奨','候補A〜Dを精度・簡潔性・安定性・確率精度の異なる候補として、Eをカテゴリ情報による補完性候補として保持する。追加分割の結果だけで再探索や自動採用をしない。現行RFを維持し、本人・Ownerの判断を待つ。今回はSoftVoting構築、重み探索、提出CSV生成、Kaggle提出、mainマージ、Exp047着手は一切行わない。']
    full='\n\n'.join(parts);(r.OUT/'exp046_owner_full_report.txt').write_text(full,encoding='utf-8')
    seeds=r.read('exp046_seed_stability_summary.csv')
    skipped=[dict(phase=x['phase'],conditions=len(x.get('conditions',[])),reason=x['reason']) for x in plan['skipped']]
    short='【CatBoost Exp040〜046 報告】\n'+table(pd.DataFrame(overview))+'\n最終候補：\n'+ '\n'.join(f"{label}: Exp{int(c['metrics']['experiment_number'])}/{c['metrics']['condition']} CV{c['metrics']['mean_validation_accuracy']*100:.4f}%, SD{c['metrics']['std_validation_accuracy']*100:.4f}pt, variant={c['config']['variant']}, params={r.key(c['specified_by_fold']['1'])}" for label,c in candidates.items())+'\n追加分割：\n'+table(seeds)+'\n重複候補：'+json.dumps(data['aliases'])+f"\n総fit={s['fits']}（保存前停止1含む）、総学習木={s['trees']}、記録実測={s['seconds']:.3f}秒。\n"+'縮小計画：'+json.dumps(skipped,ensure_ascii=False)+'\nExp019明示3条件再現・独立再予測・新規6/回帰6テスト・既存保護PASS。未知性能改善は保証しません。採用Exp012/Public0.77751を維持。詳細はanalysis/exp046_owner_full_report.txtとGitHubブランチREADMEを参照。提出・Voting構築・mainマージなし。コード付き受領確認をお願いします。'
    short=short.replace('新規6/回帰6','新規7/回帰6')
    (r.OUT/'exp046_owner_short_report.txt').write_text(short,encoding='utf-8')
    if append:
        # 巨大な実行イベント一覧はローカル詳細報告に保持し、READMEには結果と考察を掲載。
        feature_table='|構成|元情報・カテゴリ指定|\n|---|---|\n|A|従来6特徴量、カテゴリなし|\n|B|Aと同じ元情報、Sexカテゴリ|\n|C|Aと同じ元情報、Sex/Pclassカテゴリ|\n|D|C+Embarked|\n|E|C+Title|\n|F|C+CabinDeck|\n|G|C+TicketPrefix|\n|H|C+上記4追加カテゴリ全部|\n|I|Hと同じ元情報のカテゴリ対象をFold内OHE|'
        text='\n\n## CatBoost最終候補・追加CV・補完性\n\n'+feature_table+'\n\n'+ '\n\n'.join(interpretations())+'\n\n'+table(seeds)+'\n\n詳細：`analysis/exp046_owner_full_report.txt`。\n\n'+ '\n'.join(f"候補{k}: 指定値 `{r.key(v['specified_by_fold']['1'])}`、CV {v['metrics']['mean_validation_accuracy']*100:.4f}%、全Fold実効値はローカル候補JSON。" for k,v in candidates.items())+'\n\n時間管理：'+json.dumps(plan,ensure_ascii=False)+'\n\nExp046はカテゴリ8条件を省略したためpartially_completed。CV最高は84.6212%でExp019から改善なし。25分程度という記録はCV処理・診断の計測累計で、単独QA・Git・報告などを含む全作業時間ではない。元predict_secondsは学習側＋検証側合計だったため、検証側のみの再計測を`analysis/exp046_validation_inference_timings.csv`へ保存した。詳細は`exp046_timing_definitions.json`。\n'
        with (r.er.ROOT/'README.md').open('a',encoding='utf-8',newline='') as f:f.write(text)
    return short

if __name__=='__main__':report('--append' in __import__('sys').argv)
