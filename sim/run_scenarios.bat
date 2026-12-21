@echo off
chcp 65001 > nul
cd /d %~dp0
echo 통합 시나리오 7개를 자동으로 돌립니다 (실제 주행 속도, 약 35분).
echo 하나만 돌리려면: run_scenarios.bat S7
echo 실행 중에는 run_sim.bat 을 따로 켜지 마세요 (같은 포트 사용).
py scenarios.py %*
pause
