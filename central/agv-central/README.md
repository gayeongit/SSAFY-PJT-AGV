# 라즈베리파이 공통 관제 서버 — 1차 API 시뮬레이터 연동

FastAPI + SQLite. 운영자 UI는 3×3 직접 색 배치, 색 선택 버튼 오른쪽의 간단한 색별 재고,
요청 자동 생성, 준비·시작·정지, 진행·복구 화면으로 구성한다. 상황 예시·모양 선택 메뉴는 없다.
공급 AGV와 수거·적재 AGV는 같은 API를 사용하며 시뮬레이터는 별도 프로세스이다.
**현재 단계는 모의 공급/적재 통신 검증이다. 실제 JetBot의 코드·서비스·모터를 변경하지 않는다.**

## 설치 (Python 3.10 이상)

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python server.py --host 0.0.0.0 --port 8900 --data-dir data/demo
```

Windows에서는 `.venv/bin/python` 대신 `.venv/Scripts/python.exe`를 사용한다.
서버 최초 시작 시 `data/demo/credentials.json`에 역할별 키를 만든다.
UI 접속: `http://라즈베리IP:8900/`. 운영자 키만 조회하려면:

```sh
.venv/bin/python -c 'import json; print(json.load(open("data/demo/credentials.json"))["operator"])'
```

같은 네트워크의 인증된 클라이언트용 HTTP 구성이다. 인터넷 공개 배포는 포함하지 않는다.

## API 시뮬레이터 실행

각각 별도 터미널에서:

```sh
.venv/bin/python simulator.py supplier --data-dir data/demo --seed-stock
.venv/bin/python simulator.py collector --data-dir data/demo
```

공급 시뮬레이터가 미설정 재고만 빨강3·파랑3·초록2, 인계 장소 `handoff-orange`로 초기 설정한다.
UI에 **[모의 장비]**로 표시된다. 운영자가 **작업 시작**을 누르면 검사 후 바로 진행한다 (한 번에 한 작업, 12/02).
동일 층 내 미완료 물건을 공급하고 해당 층의 실제 모의 적재 성공 보고가 끝나야 다음 층을 공급한다.
중앙 서버는 준비·재고·구역·블록 상태를 검증하며 시뮬레이터는 DB를 직접 수정하지 않는다.

## 실패·보충 검증 (전용 CLI)

테스트 전용 data 디렉터리를 따로 사용한다. 적재 시뮬레이터를 다음처럼 실행하면 slot 3(2층 왼쪽)의
첫 운반에서 1회 낙하한다. 낙하 플래그는 로컬 시뮬레이터 파일에 영속 저장한다.

```sh
.venv/bin/python simulator.py collector --data-dir data/demo --loss-slot 3
```

손실→일시정지/보충 재고 대기→알림 확인→현장·수량 확인→재개를 검증한다.
보충은 공급 측 전용 이벤트로 보고하며 운영자 UI에서 재고를 임의로 바꾸지 않는다.

```sh
.venv/bin/python simulator.py supplier --data-dir data/demo --restock green=1
```

재고 추가만으로 자동 재개하지 않는다. 낙하 블록은 재사용하지 않으며 원래 목표는 증가하지 않는다.
연결 두절은 해당 시뮬레이터 프로세스를 중지해 검증한다. 구역이 점유돼 있으면 자동 해제하지 않는다.
서버 재시작 후 준비·수량·구역 상태를 다시 확인한다. 명시적 구역 복구는 실제로 비어 있음을 확인한 경우만 사용한다.
작업 종료 후 손에 남은 물건과 인계 장소의 실물은 자동 정리하지 않는다.

## 실제 공급 재고 읽기 전용 연결 (선택적 후속 단계)

**demo와 별도 DB·키**를 사용한다. 모의 공급 시뮬레이터와 같은 공급 역할로 동시에 실행하지 않는다.

```sh
.venv/bin/python server.py --host 0.0.0.0 --port 8901 --data-dir data/live
# JETBOT_ADMIN_KEY 환경 변수는 로컬에서 별도로 설정한다.
.venv/bin/python stock_bridge.py --central-url http://127.0.0.1:8901 --data-dir data/live --destination orange
```

브리지는 JetBot `/api/state`의 수거 칸 재고를 색별 합산해 보고하며 `/api/start` 등 POST를 호출하지 않는다.
이 연결만으로 공급 장비가 준비됐다고 표시하지 않으며 실제 운반 시작도 허용하지 않는다.
외부 요청 실행·층별 대기·영속 결과 outbox·실제 구역 진입 경계 제어는 JetBot 어댑터 후속 구현 사항이다.

## 검증

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

API 계약과 상태 전이는 [API.md](API.md)에 있다. 기본 연결 만료 15초는 개발 설정이며 현장 실측 후 조정한다.
실제 장비의 로컬 즉시 정지·잡힘 유지와 인식·적재 안정성 검증은 별도로 필요하다.
공식 참고: [FastAPI 테스트](https://fastapi.tiangolo.com/tutorial/testing/),
[Uvicorn 실행](https://fastapi.tiangolo.com/deployment/manually/).

## 현재 라즈베리파이 배포

- 주소: `http://70.12.231.148:8900/`
- 프로젝트: `/home/pi/agv-central`
- 활성 DB·키·시뮬레이터 상태: `/home/pi/agv-central/data/demo/`
- 사용자 서비스: `agv-central`, `agv-sim-supplier`, `agv-sim-collector`
- 로그인 종료 후에도 실행하며 전원 재인가 시 자동 시작하도록 사용자 서비스와 linger를 설정했다.
- 역할별 키는 서버 파일에서 관리하며 SSH 비밀번호를 프로젝트 파일에 저장하지 않는다.

```sh
systemctl --user status agv-central agv-sim-supplier agv-sim-collector
systemctl --user restart agv-central
# 모의 장비만 멈추기
systemctl --user stop agv-sim-supplier agv-sim-collector
# 전체 정지
systemctl --user stop agv-central agv-sim-supplier agv-sim-collector
```

중앙 프로세스를 재시작하면 PartOf 관계로 시뮬레이터도 재시작한다.
이전 작업의 완료·재고를 유지하고 진행 중이던 작업은 자동 재개하지 않는다.

2026-11-27 검증: PC·라즈베리파이에서 26개 검사 통과. 브라우저에서 받침 없는 구조 등록 차단,
빨강1·파랑1(1층) → 초록1(2층) 요청 등록·시작·3/3 안정적 모의 적재 완료·운반 중0·구역 비움 확인.
테스트에 사용한 모의 재고 차감 이력은 유지한다. UI의 현재 재고는 실제 JetBot 재고가 아니다.
