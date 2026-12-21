#!/bin/bash
# 라즈베리파이(Raspberry Pi OS Trixie, Qt 6.8.2) 빌드: 필요한 패키지 설치 + build/agv_display 생성
#   ./build_pi.sh
#   build/agv_display --live --key 운영자키 --fullscreen
set -e
cd "$(dirname "$0")"
sudo apt-get install -y cmake g++ ninja-build qt6-base-dev qt6-declarative-dev \
    qml6-module-qtquick qml6-module-qtquick-window qml6-module-qtquick-shapes \
    qml6-module-qtqml qml6-module-qtqml-workerscript
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
echo "완료: build/agv_display  (예: build/agv_display --live --key 운영자키 --fullscreen)"
