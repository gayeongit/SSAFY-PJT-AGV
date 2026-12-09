# 테트리스 · LCD 화면 (Qt 6.8 이상, 라즈베리파이 OS Trixie 기본 Qt 6.8.2)
#   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
#   build/agv_display --live
cmake_minimum_required(VERSION 3.16)
project(agv_display LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(Qt6 6.5 REQUIRED COMPONENTS Core Gui Network Qml Quick)

add_executable(agv_display
    src/main.cpp
    src/store.h src/store.cpp
    src/demosim.h src/demosim.cpp
)

# 화면(QML)은 소스 폴더에서 읽는다 (실행 파일을 옮겼으면 --qml-dir 로 지정)
target_compile_definitions(agv_display PRIVATE AGV_DISPLAY_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(MSVC)
    target_compile_options(agv_display PRIVATE /utf-8)
endif()

target_link_libraries(agv_display PRIVATE Qt6::Core Qt6::Gui Qt6::Network Qt6::Qml Qt6::Quick)

if(WIN32)
    set_target_properties(agv_display PROPERTIES WIN32_EXECUTABLE OFF)   # 콘솔에 오류 메시지 보이게
endif()
