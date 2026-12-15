@echo off
cd /d "%~dp0"
echo Starting Live BTDB1 RL Training Dashboard on http://127.0.0.1:8765 ...
.venv\Scripts\python.exe tools\training_dashboard.py --serve --open --port 8765
pause
