@echo off
cd /d "%~dp0"
echo Starting BTDB1 Offside Old School AI (C36B u143000)...
echo Press F9 or slam mouse to top-left corner anytime to STOP.
echo.
.venv\Scripts\python.exe -u -m btdb_live.run_live --mode private --old-school --live --wait-for-match --log-file logs/live_match.log --save-overlay logs/live_match_overlay.png
echo.
echo AI stopped. Full log saved to logs\live_match.log
pause
