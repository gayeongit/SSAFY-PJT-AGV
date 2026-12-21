# 쌓기 로봇 (collector)

`jetbot/`에 젯봇의 독립 관제 앱과 큐브 집기·적재 코드를 둡니다. 색(R/G/B), 적재 구역(1~3), 층(1~3)을 입력하면 창고 주시부터 집기·운반·적재까지 실행합니다. 집기 전 위치 확인이 실패하면 빈 팔을 확인하고 카메라 각도와 차체 위치를 조정해 최대 세 번 더 시도합니다.

## 젯봇에서 실행

기존 JETANK 환경의 Python 3, NumPy, OpenCV(CSI 카메라용 GStreamer 포함), SCSCtrl 및 관절 드라이버가 필요합니다. Python 3.6 환경에서는 `dataclasses` 백포트도 필요합니다. 바퀴 구동에는 설치된 `jetbot` 모듈을 사용합니다. 기존 호스트 배포에서 `wheel_runtime.zip`으로 바퀴를 구동하는 경우 그 파일을 새 `jetbot/` 디렉터리에 복사합니다.

적재 기준 영상은 로봇에 설치된 `loading-mission-current/fixtures/`에서 새 `collector/jetbot/loading-mission-current/fixtures/`로 복사합니다. 이 영상은 장비별 보정 데이터이므로 로컬에 보관합니다. 기준 영상이 없으면 사전 검사가 실패합니다.

먼저 젯봇에서 카메라나 모터를 사용하는 기존 관제 프로그램을 종료합니다. 저장소 루트에서 다음 명령으로 실행합니다.

```sh
cd collector/jetbot
python3 app.py
```

같은 네트워크의 브라우저에서 `http://젯봇IP:8080`을 열고 **큐브 옮기기**를 사용합니다. `POST /api/place-cube`는 `color`, `zone`, `layer`를 받는 이 앱의 로컬 API입니다.

## 검증

아래 사전 검사는 로봇을 움직이지 않습니다. 적재 위치 9개와 필요한 보정 파일을 확인합니다.

```sh
cd collector/jetbot
python3 loading-mission-current/loading_mission.py
python3 loading-mission-current/cube_transfer.py --preflight
```

코드 기준은 젯봇 배포본 `88e1bc38b0f9`입니다. 관절·카메라 보정과 기준 영상은 시험에 사용한 창고와 적재판 기준입니다. 실패 후 재시도 동작의 실물 성공률은 아직 확인하지 않았습니다.

## 통합 서버

[통합 서버 API](../central/agv-central/API.md)가 쌓기팀의 수거·적재 결과 보고 규약입니다. 현재 코드는 독립 관제 앱으로 실행되며 중앙 서버의 작업 수신, 인계 구역 점유, `collect`·`stack` 보고는 연동되어 있지 않습니다.

젯봇 없이 확인할 때는 가짜 쌓기 프로그램(`central/agv-central/simulator.py collector`, `sim/sim_collector.py`)을 씁니다.
