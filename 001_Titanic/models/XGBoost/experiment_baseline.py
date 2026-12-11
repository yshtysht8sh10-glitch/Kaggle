"""Exp017：標準XGBoostと事前指定3設定のCPU比較。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ensemble_runner import run_experiment

if __name__=="__main__":run_experiment("017")
