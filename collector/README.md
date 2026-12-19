# 쌓기 로봇 (collector)

`jetbot/`에 젯봇의 독립 관제 앱과 큐브 집기·적재 코드를 둡니다. 색(R/G/B), 적재 구역(1~3), 층(1~3)을 입력하면 창고 주시부터 집기·운반·적재까지 실행합니다. 한 요청에서 창고 집기는 한 번 시도합니다. 집게를 내리다 관절이 멈추면 같은 큐브와 실제 관절 위치를 다시 확인하고 하강만 최대 세 번 재시도합니다. 접촉 확인을 위해 집게를 좁혔을 때는 실측한 폭만 새 기준으로 쓰고, 다른 관절은 멈췄을 때의 위치와 비교합니다.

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

적재 제어 코드 기준은 젯봇 배포본 `bd6d370191c7`입니다. 창고 주시와 집기 모두 회전축 목표를 940눈금으로 두고, 큐브 위치를 다시 측정해 차체와 팔을 맞춥니다. 940 보정은 회전축 935~945눈금, 카메라 기울기 617~635눈금에서 수집한 기록에 기반합니다. 최신 하강 재시도 변경은 모의 시험을 통과했고, 실물 시험은 아직 진행하지 않았습니다.

## 상세 진단을 포함한 배포본 만들기

저장소에는 편집 가능한 원본을 둡니다. 젯봇 배포본처럼 정지 조건별 측정값을 기록하려면 위 기준 영상을 준비한 다음 저장소 루트에서 Python 3.9 이상으로 아래 명령을 실행합니다.

```sh
python3 collector/tools/build_loading.py /tmp/collector-loading.tar.gz
```

이 명령은 새 압축 파일만 만듭니다. 배포할 때는 압축을 새 폴더에 풀고 해당 폴더를 앱 바로 아래의 `loading-mission-current`로 사용합니다. 압축 파일에는 장비별 기준 영상이 포함되므로 로컬에 보관합니다.

## 통합 서버

[통합 서버 API](../central/agv-central/API.md)가 쌓기팀의 수거·적재 결과 보고 규약입니다. 현재 코드는 독립 관제 앱으로 실행되며 중앙 서버의 작업 수신, 인계 구역 점유, `collect`·`stack` 보고는 연동되어 있지 않습니다.
