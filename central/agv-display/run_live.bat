@echo off
chcp 65001 > nul
cd /d "%~dp0"
rem 시뮬레이터(sim\run_sim_fresh.bat) 서버 127.0.0.1:8900 에 붙기. 운영자 키는 저장소의 sim\logs\keys.json 에서 읽음
if not exist build\env.bat (
  echo build\agv_display.exe 가 없습니다. build_windows.bat 를 먼저 실행하세요.
  pause
  exit /b 1
)
call build\env.bat
build\agv_display.exe --live %*
if errorlevel 1 pause
