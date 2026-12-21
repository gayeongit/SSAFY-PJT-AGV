@echo off
chcp 65001 > nul
cd /d "%~dp0"
rem 노트북(Windows) 빌드: Qt 6.8.2 + MinGW 를 처음 한 번 내려받고(aqtinstall, 수 분), build\agv_display.exe 를 만든다.
rem 필요한 것: Python (pip). Qt 는 %USERPROFILE%\Qt 에 설치됨.
set QTVER=6.8.2
set QTROOT=%USERPROFILE%\Qt
set MINGW=%QTROOT%\Tools\mingw1310_64

python -m pip install -q aqtinstall cmake ninja || goto fail
for /f "delims=" %%i in ('python -c "import sysconfig;print(sysconfig.get_path('scripts'))"') do set PYSCRIPTS=%%i

call :findqt
if not defined QTDIR (
  echo [1/3] Qt %QTVER% 내려받는 중 ^(처음 한 번^)
  python -m aqt install-qt windows desktop %QTVER% win64_mingw -O "%QTROOT%" || goto fail
  call :findqt
)
if not defined QTDIR goto fail
if not exist "%MINGW%\bin\g++.exe" (
  echo [2/3] MinGW 컴파일러 내려받는 중 ^(처음 한 번^)
  python -m aqt install-tool windows desktop tools_mingw1310 qt.tools.win64_mingw1310 -O "%QTROOT%" || goto fail
)

set PATH=%MINGW%\bin;%QTDIR%\bin;%PYSCRIPTS%;%PATH%
echo [3/3] 빌드
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="%QTDIR%" || goto fail
cmake --build build || goto fail
rem 실행할 때 Qt DLL 을 찾도록 경로를 build\env.bat 에 적어 둠 (run_*.bat 이 읽음)
> build\env.bat echo set PATH=%MINGW%\bin;%QTDIR%\bin;%%PATH%%
echo.
echo 완료: build\agv_display.exe  (run_demo.bat / run_live.bat 로 실행)
pause
exit /b 0

:findqt
set QTDIR=
if exist "%QTROOT%\%QTVER%\mingw_64\bin\Qt6Quick.dll" set QTDIR=%QTROOT%\%QTVER%\mingw_64
if exist "%QTROOT%\%QTVER%\win64_mingw\bin\Qt6Quick.dll" set QTDIR=%QTROOT%\%QTVER%\win64_mingw
exit /b 0

:fail
echo.
echo 빌드 실패. 위 메시지를 확인하세요.
pause
exit /b 1
