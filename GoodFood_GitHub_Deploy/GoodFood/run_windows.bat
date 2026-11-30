@echo off
cd /d "%~dp0"
if not exist .venv (
  py -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist .env copy .env.example .env
findstr /C:"วาง_API_KEY_ที่นี่" .env >nul
if not errorlevel 1 (
  echo.
  echo กรุณาแก้ไขไฟล์ .env แล้วใส่ OPENAI_API_KEY ก่อน
  echo จากนั้นรันไฟล์นี้อีกครั้ง
  pause
  exit /b 0
)
uvicorn main:app --reload
