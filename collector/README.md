# 쌓기 로봇 (collector)

`jetbot/`에 젯봇의 독립 관제 앱과 큐브 집기·적재 코드를 둡니다. 색(R/G/B), 적재 구역(1~3), 층(1~3)을 입력하면 창고 주시부터 집기·운반·적재까지 실행합니다. 한 요청에서 창고 집기는 한 번 시도합니다. 노란색 집게 커버의 윤곽과 연결부를 이용해 양쪽 접촉점을 추정합니다. 목표는 30mm 큐브의 중심에서 아래로 10mm입니다. 팔꿈치가 따라오지 않으면 양쪽 집게가 충분히 깊게 들어가 있고 바닥 여유가 있는 범위에서 어깨를 내려 보정합니다. 실제 접촉점 추정값과 관절 이동량은 `warehouse_lower_pad_measured` 기록에서 확인할 수 있습니다.

집은 뒤에는 회전 높이까지 연속으로 올립니다. 적재 구역은 벽 표식으로 먼저 찾고 바닥 마커 쌍으로 정렬합니다. 마커 정렬에 실패하면 검출한 ID 조합별 영상 수와 실패 사진 경로를 `loading_markers_fallback`에 남깁니다.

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

적재 제어 코드 기준은 젯봇 배포본 `f08900069296`입니다. 창고 주시와 집기 모두 회전축 목표를 940눈금으로 두고, 큐브 위치를 다시 측정해 차체와 팔을 맞춥니다. 940 보정은 회전축 935~945눈금, 카메라 기울기 617~635눈금에서 수집한 기록에 기반합니다. 10mm 접촉 목표와 팔꿈치 정체 시 어깨 보정은 오프라인으로 확인했습니다. 이 버전의 실물 집기 시험은 아직 진행하지 않았습니다.

## 상세 진단을 포함한 배포본 만들기

저장소에는 편집 가능한 원본을 둡니다. 젯봇 배포본처럼 정지 조건별 측정값을 기록하려면 위 기준 영상을 준비한 다음 저장소 루트에서 Python 3.9 이상으로 아래 명령을 실행합니다.

```sh
python3 collector/tools/build_loading.py /tmp/collector-loading.tar.gz
```

이 명령은 새 압축 파일만 만듭니다. 배포할 때는 압축을 새 폴더에 풀고 해당 폴더를 앱 바로 아래의 `loading-mission-current`로 사용합니다. 압축 파일에는 장비별 기준 영상이 포함되므로 로컬에 보관합니다.

## 통합 서버

[통합 서버 API](../central/agv-central/API.md)가 쌓기팀의 수거·적재 결과 보고 규약입니다. 현재 코드는 독립 관제 앱으로 실행되며 중앙 서버의 작업 수신, 인계 구역 점유, `collect`·`stack` 보고는 연동되어 있지 않습니다.
