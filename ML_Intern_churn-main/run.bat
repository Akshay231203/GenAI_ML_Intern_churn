@echo off
cd /d "%~dp0"
python -m pip install xgboost -q 2>nul
python train.py
pause
