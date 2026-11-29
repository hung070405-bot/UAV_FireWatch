@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo.
echo Mo trinh duyet tai http://127.0.0.1:5000
echo Giu cua so nay mo. Nhan Ctrl+C de thoat.
.venv\Scripts\python.exe app.py
pause
exit /b
:fail
echo Cai dat that bai. Can Python 3.11 va Internet cho lan cai dau.
echo Xem README.md de cai thu cong.
pause
exit /b 1
