@echo off
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
start "" http://localhost:8076
python saw_strain.py
pause
