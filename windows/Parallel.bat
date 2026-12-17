@echo off
cd /d "%~dp0" || exit /b 1
py -3 -B parallel_bench.py
if errorlevel 1 echo Test stopped. Check the message above.
pause
