# 테트리스 · LCD 화면 (Qt 6 C++ + QML)

라즈베리파이5 + 800×480 터치 LCD에 띄울 화면. 통합 서버(`../agv-central`, :8900)에 운영자 키로 붙는다.

- 위치: `central/agv-display` (central 브랜치). **실물(LCD) 확인 전**이라 main 에는 central 을 합칠 때 같이 들어간다.
- 이 central 서버(12/02 이후 [작업 시작] 한 번에 시작, 12/08 공급 AGV 위치)가 있어야 동작한다. 11/27 원본 서버에는 못 붙는다.
- 12/09: 파이썬(PySide6) 실행부를 C++ 로 바꿈. 화면(QML)·동작은 그대로

## 구성

| 파일 | 하는 일 |
|---|---|
| `main.qml`, `qml/` | 화면 (블록·지도·애니메이션·터치). 실행 파일과 따로 두고 시작할 때 읽음 → 화면만 고칠 땐 다시 빌드 안 해도 됨 |
| `src/main.cpp` | 실행 옵션, 글꼴(Pretendard) 등록, 4x 멀티샘플링, QML 엔진 시작 |
| `src/store.cpp` | QML 타입 `Store` (`import AgvDisplay`): 서버 상태 받기(1초마다), 화면용 값 정리, 시작·정지·재개·종료 요청, 칸 사이 시간 학습·저장 |
| `src/demosim.cpp` | 데모: 서버 없이 같은 모양의 상태를 만들어 1초마다 진행 |
| `CMakeLists.txt` | Qt 6.5 이상 (라즈베리파이 Trixie 기본 Qt 6.8.2 기준으로 확인) |

## 빌드 · 실행

**노트북 (Windows)**

| 파일 | 하는 일 |
|---|---|
| `build_windows.bat` | 처음 한 번: Qt 6.8.2 + MinGW 내려받기(aqtinstall, `%USERPROFILE%\Qt`, 수 분) → `build\agv_display.exe` 빌드. C++ 고친 뒤에도 다시 실행 |
| `run_demo.bat` | 데모. 1번은 초록 한 바퀴 실패 → 12초 뒤 젯봇에서 이어서 시작한 것처럼 자동 재개 |
| `run_live.bat` | 시뮬레이터 서버(127.0.0.1:8900)에 붙기. 저장소의 `sim\run_sim_fresh.bat` 먼저 실행 |

**라즈베리파이 (Raspberry Pi OS Trixie)**

```
./build_pi.sh                     필요한 Qt 패키지 설치 + build/agv_display 빌드
build/agv_display --live --key 운영자키 --fullscreen
```

**실행 옵션** (`run_*.bat` 뒤에 붙여도 됨)

```
agv_display                       데모
agv_display --live                서버 127.0.0.1:8900, 키는 저장소의 sim/logs/keys.json 에서 자동으로 읽음
agv_display --live --url http://라즈베리파이IP:8900 --key 운영자키
agv_display --fullscreen          전체 화면 (LCD)
agv_display --idle 30             대기 화면까지 30초 (기본 120초)
agv_display --qml-dir 폴더         main.qml 위치 (실행 파일을 다른 곳으로 옮겼을 때만)
```

## 연결이 안 될 때

오른쪽 위 빨간 표시를 보고:

| 표시 | 원인 | 할 일 |
|---|---|---|
| 서버 응답 없음 | 서버가 안 켜짐, 주소 틀림 | 시뮬레이터(`sim\run_sim_fresh.bat`)나 라즈베리파이 서버가 떠 있는지, `--url` 주소 확인 |
| 운영자 키가 맞지 않음 | 키가 틀림 | 시뮬레이터: 그대로 두면 `sim/logs/keys.json` 을 다시 읽어서 붙음 (몇 초). 라즈베리파이: 실행할 때 `--key` 에 운영자 키(`data/credentials.json` 의 operator) 확인 |
| 서버 오류 숫자 | 서버가 오류 응답 | 서버 창·로그(`sim/logs/*_pi_central.log`) 확인 |

`--key` 없이 실행하면(시뮬레이터 키 자동) 키가 틀릴 때마다 `sim/logs/keys.json` 을 다시 읽는다. 그래서 LCD를 시뮬레이터보다 먼저 켜거나 시뮬레이터를 다시 켜도 LCD를 다시 켤 필요 없음.

**QML 주의 (라즈베리파이 Qt 6.8)**: 노트북의 최신 Qt 에서는 되는데 6.8 에서 안 되는 것이 있다. 예: `short` 같은 예약어를 속성 이름으로 쓰면 6.8 에서 화면이 안 뜸 (12/09 `BuildPanel.qml` 에서 고침). 화면을 고치면 Qt 6.8 로 빌드한 실행 파일로 한 번 띄워 볼 것.

## 화면

- **배치**: 빈 칸을 눌러 얹기, 같은 색 블록을 누르면 빼기(위 블록은 한 칸씩 내려옴), 다른 색이면 바꾸기. 빗자루 = 전체 비우기, 화살표 = 되돌리기(30번). 1초 길게 눌러 시작
- **진행**: 왼쪽 트랙 지도(공급 AGV가 칸 사이 이동, 들고 있는 블록 색 표시, 인계 칸, 쌓기 AGV), 오른쪽 위 **NEXT**(쌓일 순서 예상, 첫 블록은 크게), 오른쪽 아래 적재 수와 작은 탑. 오고 있는 블록 자리는 그 색으로 깜빡임. 길게 누르면 정지
  - NEXT 순서: 쌓기 AGV가 든 것 → 인계 칸 → 공급 AGV가 든 것 → 아직 안 집은 것. 안 집은 것은 층마다, 공급 AGV가 진행 방향으로 돌며 처음 만나는 칸에 있는 색부터라고 예상(칸별 재고 기준). 못 집고 다시 찾으러 가면 그 색 블록에 주황 회전 화살표
- **트랙 상세**: 진행 화면 `상세 ›` → 지도를 크게, 칸마다 이름 밑에 젯봇 화면에 등록한 재고(`블록 ×개수`), 확인이 필요한 칸은 주황 `확인 필요`, 아래에 합계. `‹ 돌아가기` 또는 멈추면 닫힘
- **멈춤**: 누가 왜 멈췄는지와 할 일. 공급 AGV 실패는 젯봇에서 이어서 시작하면 자동 재개
- **완료**: 결과 + 새 작업
- **장비 상태**: 위쪽 로봇 알약을 누르면 열림 (보기 전용)
- **대기 화면**: 작업이 없을 때 터치가 없으면 뜨고, 누르면 사라짐. 작업 중·멈춤 중에는 안 뜸

## 서버와 주고받는 것

`GET /api/v1/state` 1초마다, 시작은 `POST /api/v1/requests`, 정지·재개·종료는 `POST /api/v1/requests/{id}/{pause|resume|end}` (운영 웹 화면과 같은 API, 운영자 키).

지도 위 공급 AGV는 서버 `robots[supplier]`의 `station`(도착한 칸)·`phase`(단계)·`heading`(진행 방향)·`station_since`·`phase_since`를 쓴다 (12/08 central, `jetbot_supplier.py`가 보냄). 놓는 칸은 `destination`.

- 젯봇은 칸에 **도착했을 때만** 현재 칸을 알려 준다. 그래서 주행 단계(`searching`·`transporting`)면 출발 시각부터 다음 칸까지 예상 시간에 맞춰 미리 움직이고, 다음 칸 바로 앞에서 도착 소식을 기다렸다가 들어간다.
- 칸 사이 시간은 `Store`(C++)가 실제 도착 시각으로 칸마다 배운다. 처음 한 바퀴는 8초(데모 3초)로 가정해서, 실제가 더 느리면 다음 칸 앞에서 잠깐 기다리는 것처럼 보인다.
- 배운 시간은 앱 폴더 `segment_times.ini`에 서버 주소별로 저장돼서(시뮬레이터 127.0.0.1 / 라즈베리파이 IP 따로), 다시 켜도 그대로 쓴다. 데모는 저장 안 함. 파일을 지우면 처음부터 다시 배운다.
- 예전 central(위치를 안 보내는 서버)에 붙이면 놓는 칸에 서 있는 것으로 보인다.

칸별 재고(12/09)는 같은 `robots[supplier]`의 `stations`(칸 → `role`·`needs_check`·`inventory{red,blue,green}`, 젯봇 화면 등록 재고)를 쓴다. NEXT 예상과 트랙 상세 화면에만 쓰고, 없으면(예전 서버) NEXT는 슬롯 순서대로, 상세 화면은 "칸별 재고를 아직 못 받았어요"를 띄운다.

블록은 그림 파일 없이 QML 도형으로 그린다(`qml/PlasticFaces.qml`: 모서리 살짝, 윗면 반사 띠, 앞 모서리 빛). 탑의 놓인 블록과 NEXT·상세의 작은 블록(`qml/Block.qml`)이 같은 모양.

글꼴: Pretendard (SIL OFL, `fonts/OFL-Pretendard.txt`)
