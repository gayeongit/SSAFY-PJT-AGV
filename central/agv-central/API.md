# 공통 API v1

중앙 서버는 물리 장비를 제어하지 않는다. 각 AGV가 같은 API로 상태와 확인된 결과를 보고한다.
운영자 UI에는 상황 예시·시뮬레이터 조작을 넣지 않는다.

## 식별과 인증

`Authorization: Bearer <역할별 키>`: operator / supplier / collector.
키는 `data/credentials.json`에 최초 생성된다. 운영자는 로봇 키를 사용하지 않는다.
각 로봇은 session을 발급받고 상태 보고마다 증가하는 seq를 보낸다.
새 session은 이전 session을 무효화하며 진행 작업을 정지하고 점유 구역은 재확인 대상으로 둔다.
기존 session으로 재접속할 때 seq와 미전송 이벤트를 보존한다.

`layout`은 **아래층부터** 3행, 각 3칸이며 색은 `red|blue|green|null`이다.
`slot = row * 3 + col`, row/col은 0부터 시작한다. 순위는 row+1이다.
서버가 받침 유무와 전체 층 합산 재고를 검사하고 단위 블록별 공급 할당을 만든다.
목적지는 공급 측 config의 물리 장소 ID와 일치해야 한다.

## 운영자

| 메서드·경로 | 입력·의미 |
|---|---|
| GET /api/v1/state | 작업·재고·준비·점유 조회 |
| POST /api/v1/requests/validate | `{layout}`; 구조·요청 수량·부족량 검사 |
| POST /api/v1/requests | `{layout,destination}` + `Idempotency-Key`; 검사·할당·**바로 시작**을 한 번에 처리. 양쪽 준비·인계 구역·재고·다른 작업 중 하나라도 막히면 아무것도 저장하지 않고 409 (`details` 에 막는 이유 목록). 한 번에 한 작업만 (12/02, 대기열 없음) |
| POST /api/v1/requests/{id}/pause | `{version}`; 중앙 작업 정지(로컬 비상 정지의 대체 수단 아님) |
| POST /api/v1/requests/{id}/resume | `{version}`; 시작을 막는 것이 없으면 재개 (12/02: 현장 확인 체크·알림 확인 없음) |
| POST /api/v1/requests/{id}/end | `{version}`; 미집기 할당만 해제, 실물·운반 중 보존 |
| POST /api/v1/zone/recover | `{physically_empty:true,note}`; 현장 확인 후 명시적 구역 복구 |

## 로봇

| 메서드·경로 | 입력·의미 |
|---|---|
| POST /api/v1/robots/me/session | `{}`; session 발급 |
| PUT /api/v1/robots/me/status | `{session,seq,ready,mode,reason,position?}`; position(선택, 화면 표시 전용) = `{station,phase,heading,station_age,phase_age,stations}` → `/state` robots 에 `station,phase,heading,station_since,phase_since,stations` (stations = 칸별 `{role,needs_check,inventory{red,blue,green}}`, 젯봇 화면 등록 재고) |
| PUT /api/v1/supplier/config | `{destination}`; 공급 측 전용 |
| PUT /api/v1/supplier/stock | `{session,seq,counts:{red,blue,green},needs_check}`; 공급 측 전용 |
| GET /api/v1/robots/me/commands | 현재 층에서 자기 역할이 처리할 후보. 자동 물리 동작 명령은 아님 |
| POST /api/v1/robots/me/reserve | `{job_id,slot,attempt}`; 적재 측 수거 예약 |
| POST /api/v1/robots/me/zone/acquire | `{job_id}`; 한 대만 승인, token 반환 |
| POST /api/v1/robots/me/zone/enter | `{token}`; 실제 진입 보고 |
| POST /api/v1/robots/me/zone/exit | `{token,exit_confirmed:true}`; 완전 퇴장 보고 |
| POST /api/v1/robots/me/events | 아래 결과 이벤트; 영속 저장 후 ACK |
| POST /api/v1/robots/me/records | 12/11 운영 기록 (아래); 작업·재고·구역은 바꾸지 않음 |
| POST /api/v1/robots/me/photos | 12/11 실패 사진 1장 (아래) |

이벤트 공통: `{event_id,session,kind,job_id,slot,attempt}`.
`pick`(공급 잡힘), `drop`(공급 인계 놓기), `collect`(적재 측 잡힘), `stack`(안정적 적재). 12/02: 낙하·무너짐 복구는 지원하지 않아 `loss`·`restock` 보고는 받지 않는다 (403).
drop/collect에는 `zone_token`, stack에는 `stable_confirmed:true`가 추가된다.
실패·불확실 상태를 실제 성공 이벤트로 보고하지 않는다.

같은 event_id+내용은 1회만 반영한다. 같은 ID에 다른 내용은 거절한다.
slot+attempt가 과거인 결과는 거절한다.
아래층 전체의 stack 확인 전 다음 층 pick을 거절한다.
재고 예약만으로 물리 재고를 줄이지 않고, 실물 성공 이벤트에서만 차감한다.

## 운영 기록 (12/11, 대시보드·챗봇·QA용)

`/robots/me/records` 공통: `{event_id,kind,run_id,job_id,ts,data}`. 같은 event_id+내용은 1회만 저장(중복은 `duplicate:true`).
세션을 확인하지 않는다(재연결 뒤 늦게 와도 보관). 작업·블록·재고·구역은 바꾸지 않아 배차에 영향이 없다.

| kind | data | 저장 |
|---|---|---|
| `run_started` | `{resumed}` | `runs` 시작 |
| `run_ended` | `{end_reason, drive_dirs[]}` | `runs` 끝, 주행 로그 폴더 이름 |
| `pick_attempt` | `{station, wanted[], color, result, reason_code, detail, duration_s}` | `pick_attempts` 1줄 |
| `lap_fail` | `{station, wanted[], stage}` | `events` 1줄 |

집기 `reason_code`: `picked`, `not_found`, `aim_*`, `no_distance`, `out_of_reach`, `empty`, `no_stop` (젯봇 pick_log.csv 결과 그대로. 시뮬레이터는 `missed`/`not_found`까지만).

실패 사진 `POST /robots/me/photos?event_id=&name=&sha256=`: 본문은 JPEG/PNG 그대로(최대 1MB). 이미 받은 `pick_attempt`·`lap_fail` 기록에만 붙는다.
기록이 아직 없으면 409 `record_missing`(연결 프로그램이 다음에 다시 보냄), 체크섬·형식·이름이 틀리면 422. 같은 event_id+name+체크섬은 1회만 저장.
파일은 `data/photos/<날짜>/<event_id>_<name>`, 목록은 `photos` 테이블. 젯봇은 집기 실패 때 탐색 진단 사진(칸 방향별 후보 표시)과 마지막 조준 사진, 한 바퀴 실패 때 멈춘 칸의 카메라 사진을 보낸다(1건당 최대 4장, 가로 640 이하 JPEG).

중앙이 스스로 남기는 기록:

| 테이블 | 언제 |
|---|---|
| `jobs.started`, `jobs.finished` | 작업 시작, 완료·종료 |
| `pauses` | running→paused 때 1줄 (`reason_code`, `robot`, `reason`), paused→running 때 `ended`·`resumed_by`(operator/supplier/collector), 정지 중 종료면 `job_ended` |
| `links` | 15초 넘게 끊겼던 로봇이 다시 보고할 때 `lost`(마지막 보고)·`back` |
| `positions` | 로봇의 칸이 바뀔 때만 |

### 조회 (읽기 전용, 대시보드·챗봇용)

운영자 키 또는 조회용 키(`credentials.json`의 `viewer`, 없으면 서버 시작 때 자동 추가)로 호출한다. 기록을 바꾸지 않는다.
공통 쿼리: `since`, `until`(서버 시각 초, [since, until)), `limit`(0~500, 기본 100). 브라우저 확인 페이지: `GET /records`.

| GET 경로 | 내용 |
|---|---|
| /api/v1/records/summary | QA 지표 한 번에: 작업(완료율, 사람 개입 없이 완료율 = 멈춤 0회 완료 ÷ 끝난 작업, 평균 작업·블록당 시간), 집기(성공률, 실패 이유별), 멈춤(이유별, 재개까지 평균), 연결 끊김 |
| /api/v1/records/jobs | 작업별 시작·끝·걸린 시간·블록·멈춤 횟수 |
| /api/v1/records/picks | 집기 시도 목록 + 칸별 성공률·실패 이유별 건수. `station`, `color`, `result` 로 거르기 |
| /api/v1/records/pauses | 멈춤 목록(멈춰 있던 시간) + 이유별 건수, 재개까지 평균 |
| /api/v1/records/links | 연결 끊김 목록과 합계 시간 |
| /api/v1/records/runs | 실행 목록(끝난 이유, 주행 폴더, 집기 수) |
| /api/v1/records/photos | 실패 사진 목록: 실패 1건(집기 실패·한 바퀴 실패)마다 시각·칸·이유·사진 ID. `job_id` 로 거르기, `limit` 은 실패 건수(기본 30) |
| /api/v1/records/photos/{id} | 사진 파일 |

집기 성공률은 정지로 중단된 시도(`interrupted`)를 빼고 계산한다. 진행 중인 작업은 완료율에 넣지 않는다.

멈춤 `reason_code`: `user_stop`, `link_lost`, `server_restart`, `reconnect`, `lap_fail`, `carrying`, `stock_shortage`, `stock_unknown`, `not_ready`, `robot_error`, `other`.

## 운영 기록 챗봇 (12/21)

| 요청 | 역할 | 하는 일 |
|---|---|---|
| POST /api/v1/chat | operator, viewer | `{"messages": [{"role": "user", "content": "오늘 집기 성공률은?"}]}` (최근 대화 포함 최대 20개, 1개 1000자). 답: `answer`, `tools`(조회한 것), `photos`(실패 사진 묶음), `model`, `seconds`, `routed`(`code`·`model`·`control`) |
| GET /api/v1/chat/model | operator, viewer | 연결된 LLM (`provider`, `model`, `url`) |

조회 함수(읽기 전용): `get_status`, `get_jobs`, `get_pick_stats`, `get_pauses`, `get_photos`, `get_guide`. 제어 함수는 없습니다.
LLM 서버에 못 붙으면 503 `llm_unavailable`, 다른 질문에 답하는 중이면 429 `busy`. 설정: `data/live/llm.json` 또는 환경 변수 `AGV_LLM_PROVIDER`·`AGV_LLM_URL`·`AGV_LLM_MODEL`·`AGV_LLM_KEY`.

## 상태와 장애

작업: running → completed. 실패·정지는 paused, 종료는 ended. 12/02부터 '시작 대기(queued)' 상태와 `start` 명령은 없음. `/state` 의 `job` 이 지금 작업(없으면 직전 작업), `start_blockers` 가 새 작업 시작·재개를 막는 이유.
블록: demand → supplier_carry → handoff → collector_carry → placed.

구역: free → granted → occupied → 실제 완전 퇴장 확인 → free.
재시작·재연결 시 점유를 확인 필요로 유지하고 시간 초과로 자동 해제하지 않는다.
개발용 연결 유효기간은 `--state-max-age`(기본 15초), 장비 실측 전 운영 기준으로 확정한 값이 아니다.
물리 로봇은 통신 유실 시 로컬 정지·잡힘 유지, 진입 경계·외부 대기·완전 퇴장 확인을 별도로 구현해야 한다.

## 현재 범위

중앙 서버·운영자 UI·공급/적재 API 시뮬레이터와 읽기 전용 공급 재고 브리지를 구현한다.
실제 JetBot의 외부 요청 실행·영속 outbox·구역 진입 제어·적재 결과 연결은 후속 작업이다.
원본 JetBot 파일과 8890 서버를 이 프로젝트가 수정·재시작하지 않는다.
