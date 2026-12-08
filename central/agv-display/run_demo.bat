@echo off
chcp 65001 > nul
cd /d "%~dp0"
rem 데모: 서버 없이 가짜 작업이 돌아감
python run.py
if errorlevel 1 pause
