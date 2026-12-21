@echo off
chcp 65001 > nul
cd /d %~dp0
echo 시뮬레이터에 필요한 파이썬 패키지를 설치합니다 (Python 3.10 이상, py 명령 필요)
py -m pip install numpy opencv-python fastapi uvicorn
echo.
echo 설치 끝. run_sim.bat 을 실행하세요.
pause
