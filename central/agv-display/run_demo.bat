@echo off
chcp 65001 > nul
cd /d "%~dp0"
rem 데모: 서버 없이 가짜 작업이 돌아감
if not exist build\env.bat (
  echo build\agv_display.exe 가 없습니다. build_windows.bat 를 먼저 실행하세요.
  pause
  exit /b 1
)
call build\env.bat
build\agv_display.exe %*
if errorlevel 1 pause
