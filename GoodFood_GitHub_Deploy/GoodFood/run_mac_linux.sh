#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if [ ! -f .env ]; then cp .env.example .env; fi
if grep -q 'วาง_API_KEY_ที่นี่' .env; then
  echo 'แก้ไขไฟล์ .env เพื่อใส่ OPENAI_API_KEY ก่อน แล้วรันสคริปต์อีกครั้ง'
  exit 0
fi
set -a; source .env; set +a
uvicorn main:app --reload
