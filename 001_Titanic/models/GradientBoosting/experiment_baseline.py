"""Exp016：標準Gradient Boostingと指定3設定（重複は再学習しない）。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ensemble_runner import run_experiment

if __name__=="__main__":run_experiment("016")
