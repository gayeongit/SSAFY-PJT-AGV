# 테트리스 · LCD 화면 (QML)

라즈베리파이5 + 800×480 터치 LCD에 띄울 화면. 통합 서버(`../agv-central`, :8900)에 운영자 키로 붙는다. 지금은 PySide6로 실행하고, 화면(`main.qml`, `qml/`)은 나중에 C++ 앱으로 그대로 옮길 수 있다.

- 위치: `central/agv-display` (central 브랜치, 12/08). **실물(LCD) 확인 전**이라 main 에는 central 을 합칠 때 같이 들어간다.
- 이 central 서버(12/02 이후 [작업 시작] 한 번에 시작, 12/08 공급 AGV 위치)가 있어야 동작한다. 11/27 원본 서버에는 못 붙는다.

## 실행 (노트북)

| 파일 | 하는 일 |
|---|---|
| `run_demo.bat` | 서버 없이 가짜 작업이 돌아가는 데모. 1번은 초록 한 바퀴 실패 → 12초 뒤 젯봇에서 이어서 시작한 것처럼 자동 재개 |
| `run_live.bat` | 시뮬레이터 서버(127.0.0.1:8900)에 붙기. 저장소의 `sim\run_sim_fresh.bat` 먼저 실행 |

직접 실행하면 옵션을 줄 수 있다.

```
python run.py                     데모
python run.py --live              서버 127.0.0.1:8900, 키는 저장소의 sim\logs\keys.json 에서 자동으로 읽음
python run.py --live --url http://라즈베리파이IP:8900 --key 운영자키
python run.py --fullscreen        전체 화면 (LCD)
python run.py --idle 30           대기 화면까지 30초 (기본 120초)
```

필요한 것: Python + PySide6 6.8 이상 (`pip install PySide6`). Qt 따로 설치 필요 없음.

## 화면

- **배치**: 빈 칸을 눌러 얹기, 같은 색 블록을 누르면 빼기(위 블록은 한 칸씩 내려옴), 다른 색이면 바꾸기. 빗자루 = 전체 비우기, 화살표 = 되돌리기(30번). 1초 길게 눌러 시작
- **진행**: 왼쪽 트랙 지도(공급 AGV가 칸 사이 이동, 들고 있는 블록 색 표시, 인계 칸, 쌓기 AGV), 오른쪽 적재 수와 작은 탑. 오고 있는 블록 자리는 그 색으로 깜빡임. 길게 누르면 정지
- **멈춤**: 누가 왜 멈췄는지와 할 일. 공급 AGV 실패는 젯봇에서 이어서 시작하면 자동 재개
- **완료**: 결과 + 새 작업
- **장비 상태**: 위쪽 로봇 알약을 누르면 열림 (보기 전용)
- **대기 화면**: 작업이 없을 때 터치가 없으면 뜨고, 누르면 사라짐. 작업 중·멈춤 중에는 안 뜸

## 서버와 주고받는 것

`GET /api/v1/state` 1초마다, 시작은 `POST /api/v1/requests`, 정지·재개·종료는 `POST /api/v1/requests/{id}/{pause|resume|end}` (운영 웹 화면과 같은 API, 운영자 키).

지도 위 공급 AGV는 서버 `robots[supplier]`의 `station`(도착한 칸)·`phase`(단계)·`heading`(진행 방향)·`station_since`·`phase_since`를 쓴다 (12/08 central, `jetbot_supplier.py`가 보냄). 놓는 칸은 `destination`.

- 젯봇은 칸에 **도착했을 때만** 현재 칸을 알려 준다. 그래서 주행 단계(`searching`·`transporting`)면 출발 시각부터 다음 칸까지 예상 시간에 맞춰 미리 움직이고, 다음 칸 바로 앞에서 도착 소식을 기다렸다가 들어간다.
- 칸 사이 시간은 실제 도착 시각으로 칸마다 배운다. 처음 한 바퀴는 8초(데모 3초)로 가정해서, 실제가 더 느리면 다음 칸 앞에서 잠깐 기다리는 것처럼 보인다.
- 배운 시간은 앱 폴더 `segment_times.ini`에 서버 주소별로 저장돼서(시뮬레이터 127.0.0.1 / 라즈베리파이 IP 따로), 다시 켜도 그대로 쓴다. 데모는 저장 안 함. 파일을 지우면 처음부터 다시 배운다.
- 예전 central(위치를 안 보내는 서버)에 붙이면 놓는 칸에 서 있는 것으로 보인다.

## 라즈베리파이 (Trixie, Qt 6.8)

화면은 Qt 6.8 기능만 쓴다. 옮기는 방법은 두 가지.
- 그대로: PySide6를 설치하고(apt 패키지 이름은 라즈베리파이에서 `apt search pyside6`로 확인, 없으면 pip)  `python3 run.py --live --fullscreen`
- C++: `main.cpp`(엔진 실행 + 글꼴 등록)만 새로 쓰고 `qt6-base-dev qt6-declarative-dev cmake`로 빌드. QML 파일은 그대로

글꼴: Pretendard (SIL OFL, `fonts/OFL-Pretendard.txt`)
