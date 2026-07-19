@echo off
cd /d "%~dp0"
start "Trading Bot" cmd /k python -m bot.main --paper
start "Clipboard Watcher" cmd /k python -m bot.clipboard_watcher
start "Dashboard" cmd /k python -m streamlit run dashboard.py
timeout /t 4 /nobreak >nul
start http://localhost:8501
