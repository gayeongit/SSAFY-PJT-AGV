#!/bin/sh
# 젯봇(JETANK 이미지) 안에서 실행. 실제 카메라·모터를 사용합니다.
cd "$(dirname "$0")/jetank_dispatch" || exit 1
exec python3 server.py --hardware --port 8890
