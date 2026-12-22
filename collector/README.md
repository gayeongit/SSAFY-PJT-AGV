# 쌓기 로봇 (collector)

`jetbot/`에 젯봇의 독립 관제 앱과 큐브 집기·적재 코드를 둡니다. 색(R/G/B), 적재 구역(1~3), 층(1~3)을 입력하면 창고 주시부터 집기·운반·적재까지 실행합니다. 한 요청에서 창고 집기는 한 번 시도합니다. 큐브 위치와 팔의 실제 관절값으로 집기 경로를 계산합니다.

집은 뒤에는 회전 높이까지 연속으로 올립니다. 적재 구역은 벽 표식으로 먼저 찾고 바닥 마커 쌍으로 정렬합니다. 마커 정렬에 실패하면 검출한 ID 조합별 영상 수와 실패 사진 경로를 `loading_markers_fallback`에 남깁니다.

## 젯봇에서 실행

기존 JETANK 환경의 Python 3, NumPy, OpenCV(CSI 카메라용 GStreamer 포함), SCSCtrl 및 관절 드라이버가 필요합니다. Python 3.6 환경에서는 `dataclasses` 백포트도 필요합니다. 바퀴 구동에는 설치된 `jetbot` 모듈을 사용합니다. 기존 호스트 배포에서 `wheel_runtime.zip`으로 바퀴를 구동하는 경우 그 파일을 새 `jetbot/` 디렉터리에 복사합니다.

적재 기준 영상은 로봇에 설치된 `loading-mission-current/fixtures/`에서 새 `collector/jetbot/loading-mission-current/fixtures/`로 복사합니다. 이 영상은 장비별 보정 데이터이므로 로컬에 보관합니다. 기준 영상이 없으면 사전 검사가 실패합니다.

먼저 젯봇에서 카메라나 모터를 사용하는 기존 관제 프로그램을 종료합니다. 저장소 루트에서 다음 명령으로 실행합니다.

```sh
cd collector/jetbot
python3 app.py
```

관제 기기의 IP를 `CUBE_DASHBOARD_IPS`에 쉼표로 구분해 등록한 뒤 서버를 시작합니다. 관제 화면에서 `http://젯봇IP:8080`을 열고 **큐브 옮기기**를 사용합니다. 로컬 버튼은 `POST /api/local/place-cube`를 호출합니다.

**Listen**은 서버 시작 시 꺼져 있습니다. 켜면 로컬 작업 시작을 막고 외부 요청을 한 번에 한 건씩 받습니다. 외부 요청은 `POST /api/place-cube`에 `{"color":"red","zone":1,"layer":1}` 형식으로 보내며 `X-Cube-Control` 헤더에 `CUBE_CONTROL_TOKEN` 값을 넣습니다. 두 설정은 환경 변수 또는 실행 계정만 읽고 쓸 수 있는 `~/.config/jetbot/bridge.env`에 저장합니다.

## 검증

아래 사전 검사는 로봇을 움직이지 않습니다. 적재 위치 9개와 필요한 보정 파일을 확인합니다.

```sh
cd collector/jetbot
python3 loading-mission-current/loading_mission.py
python3 loading-mission-current/cube_transfer.py --preflight
```

창고 주시와 집기의 회전축 목표는 940눈금이고 왼쪽 보기 목표는 63눈금입니다. 세 구역 모두 1번 구역의 층별 목표 깊이를 사용합니다. 구역별 기준 영상과 높이는 유지합니다. 집게를 열기 전에는 큐브 밑변이 380픽셀 미만인지 확인하고 밑변이 잘리면 카메라를 내려 한 번 더 확인합니다.

## 상세 진단을 포함한 배포본 만들기

저장소에는 편집 가능한 원본을 둡니다. 젯봇 배포본처럼 정지 조건별 측정값을 기록하려면 위 기준 영상을 준비한 다음 저장소 루트에서 Python 3.9 이상으로 아래 명령을 실행합니다.

```sh
python3 collector/tools/build_loading.py /tmp/collector-loading.tar.gz
```

이 명령은 새 압축 파일만 만듭니다. 배포할 때는 압축을 새 폴더에 풀고 해당 폴더를 앱 바로 아래의 `loading-mission-current`로 사용합니다. 압축 파일에는 장비별 기준 영상이 포함되므로 로컬에 보관합니다.

## 통합 서버

[통합 서버 API](../central/agv-central/API.md)가 쌓기팀의 수거·적재 결과 보고 규약입니다. 현재 코드는 독립 관제 앱으로 실행되며 중앙 서버의 작업 수신, 인계 구역 점유, `collect`·`stack` 보고는 연동되어 있지 않습니다.
