@echo off
chcp 65001 > nul
cd /d %~dp0
echo 이전 시뮬레이션 상태(출발 칸, 테두리 등록, 중앙 작업 기록)를 지우고 새로 시작합니다.
echo 주행 사진과 로그는 지우지 않습니다.
py run_sim.py --fresh %*
pause
