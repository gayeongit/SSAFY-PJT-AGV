#!/bin/sh
# 라즈베리파이 최초 설치 (Python 3.10 이상 필요)
set -e
cd "$(dirname "$0")/agv-central"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
mkdir -p data/live
chmod 700 data data/live
echo "설치 완료. 젯봇 관리자 키를 agv-central/data/live/jetbot-key.txt 에 저장한 뒤 start_pi.sh 를 실행하세요."
