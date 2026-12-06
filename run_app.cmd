@echo off
REM Lance l interface GreenMission AI (Windows)
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 %*
) else (
  python -m streamlit run app.py --server.port 8501 %*
)
