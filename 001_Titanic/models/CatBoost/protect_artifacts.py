"""既存成果物と公開済みソースをSHA256で保護。検証対象の内容を更新しない。"""
import subprocess,json,sys
from pathlib import Path
import optimization_runner as r

MANIFEST=r.OUT/'exp040_preservation_manifest.json'
def capture():
    assert not MANIFEST.exists()
    paths=[Path(p) for p in subprocess.check_output(['git','ls-files'],text=True).splitlines()]
    paths += [p for root in [r.OUT,r.er.ROOT/'data',r.er.ROOT/'submissions'] for p in root.rglob('*') if p.is_file() and p!=MANIFEST]
    # 既存ファイルのみを列挙するため、新規実験成果物は後から対象へ混入しない。
    r.er.write_json(MANIFEST,{str(p.resolve()):r.sha(p) for p in paths if p.is_file()})
    print('Protected',len(paths),'files',flush=True)
def verify():
    original=json.loads(MANIFEST.read_text(encoding='utf-8'));checks=[]
    for p,digest in original.items():
        if Path(p).name in ['README.md','experiments.csv'] and Path(p).parent==r.er.ROOT:continue
        assert r.sha(p)==digest,p
        checks.append(p)
    r.er.write_json(r.OUT/'exp046_preservation_verification.json',dict(status='PASS',files=len(checks)))
    print('Protection PASS',len(checks))
if __name__=='__main__':capture() if sys.argv[1]=='capture' else verify()
