"""Exp018：標準LightGBMと指定比較。警告・実深さ・葉数も記録する。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ensemble_runner import run_experiment

if __name__=="__main__":run_experiment("018")
