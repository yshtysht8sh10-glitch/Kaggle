"""Exp019：数値/カテゴリ/追加カテゴリと、数値入力での指定3設定を比較。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ensemble_runner import run_experiment

if __name__=="__main__":run_experiment("019")
