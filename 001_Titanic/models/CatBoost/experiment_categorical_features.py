"""Exp045：元情報を揃えてネイティブカテゴリとOHEを比較する。"""
from itertools import product
import json
import optimization_runner as r

def run():
    base=json.loads((r.OUT/f'{r.prefix(44)}_selection.json').read_text(encoding='utf-8'))['best_config']
    basic=r.evaluate(45,r.configs(45,base),phase='features')
    native=r.rank(basic[~basic.variant.isin(['A','I'])]);best=native.iloc[0];config=json.loads(best.config_key)
    checkpoint=next(x for x in r.registry().values() if x['config']==config and x['cv_seed']==42)
    actual=r.load(checkpoint['paths']['1'])['resolved_params'];conditions=[]
    for boosting,onehot in product(['Plain','Ordered'],[2,10]):
        c=dict(params=dict(config['params']),variant=config['variant'])
        # 既定値と同じ組は指定内容も元と同じにして、既存5Foldを再利用する。
        if boosting!=actual['boosting_type'] or onehot!=actual['one_hot_max_size']:
            c['params'].update(boosting_type=boosting,one_hot_max_size=onehot)
        conditions.append(c)
    extra=r.evaluate(45,conditions,phase='category_modes')
    r.combine(45,[('features',basic),('category_modes',extra)])
    r.er.write_json(r.OUT/'exp045_category_mode_selection.json',dict(native_variant=config['variant'],selection_before_modes=best.to_dict(),selected_modes=[json.loads(x) for x in extra.config_key]))

if __name__=='__main__':run()
