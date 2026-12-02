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
| POST /api/v1/requests/{id}/ack | `{version}`; 알림만 확인, 재개하지 않음 |
| POST /api/v1/requests/{id}/resume | `{version,scene_confirmed:true}`; 부족분 확보·준비 확인 후 재개 |
| POST /api/v1/requests/{id}/end | `{version}`; 미집기 할당만 해제, 실물·운반 중 보존 |
| POST /api/v1/zone/recover | `{physically_empty:true,note}`; 현장 확인 후 명시적 구역 복구 |

## 로봇

| 메서드·경로 | 입력·의미 |
|---|---|
| POST /api/v1/robots/me/session | `{}`; session 발급 |
| PUT /api/v1/robots/me/status | `{session,seq,ready,mode,reason}` |
| PUT /api/v1/supplier/config | `{destination}`; 공급 측 전용 |
| PUT /api/v1/supplier/stock | `{session,seq,counts:{red,blue,green},needs_check}`; 공급 측 전용 |
| GET /api/v1/robots/me/commands | 현재 층에서 자기 역할이 처리할 후보. 자동 물리 동작 명령은 아님 |
| POST /api/v1/robots/me/reserve | `{job_id,slot,attempt}`; 적재 측 수거 예약 |
| POST /api/v1/robots/me/zone/acquire | `{job_id}`; 한 대만 승인, token 반환 |
| POST /api/v1/robots/me/zone/enter | `{token}`; 실제 진입 보고 |
| POST /api/v1/robots/me/zone/exit | `{token,exit_confirmed:true}`; 완전 퇴장 보고 |
| POST /api/v1/robots/me/events | 아래 결과 이벤트; 영속 저장 후 ACK |

이벤트 공통: `{event_id,session,kind,job_id,slot,attempt}`.
`pick`(공급 잡힘), `drop`(공급 인계 놓기), `collect`(적재 측 잡힘), `stack`(안정적 적재), `loss`(확정 손실).
drop/collect에는 `zone_token`, stack에는 `stable_confirmed:true`가 추가된다.
공급 측 보충은 `{event_id,session,kind:'restock',color,quantity}`로 별도 보고한다.
실패·불확실 상태를 실제 성공 이벤트로 보고하지 않는다.

같은 event_id+내용은 1회만 반영한다. 같은 ID에 다른 내용은 거절한다.
slot+attempt가 과거인 결과는 거절한다. 보충 재개 때 attempt가 증가한다.
아래층 전체의 stack 확인 전 다음 층 pick을 거절한다.
재고 예약만으로 물리 재고를 줄이지 않고, 실물 성공 이벤트에서만 차감한다.
손실 보충은 원래 목표를 늘리지 않으며 별도 보충 기록으로 남긴다.

## 상태와 장애

작업: running → completed. 실패·정지는 paused / waiting_stock, 종료는 ended. 12/02부터 '시작 대기(queued)' 상태와 `start` 명령은 없음. `/state` 의 `job` 이 지금 작업(없으면 직전 작업), `start_blockers` 가 새 작업 시작·재개를 막는 이유.
블록: demand → supplier_carry → handoff → collector_carry → placed.
손실: needs_replacement → (운영자 재개·재고 확보) demand(attempt+1).
붕괴는 영향받은 위층부터 실제 상태 확인 후 loss를 보고한다. 불명확하면 정지·확인하며 임의 손실 확정 금지.

구역: free → granted → occupied → 실제 완전 퇴장 확인 → free.
재시작·재연결 시 점유를 확인 필요로 유지하고 시간 초과로 자동 해제하지 않는다.
개발용 연결 유효기간은 `--state-max-age`(기본 15초), 장비 실측 전 운영 기준으로 확정한 값이 아니다.
물리 로봇은 통신 유실 시 로컬 정지·잡힘 유지, 진입 경계·외부 대기·완전 퇴장 확인을 별도로 구현해야 한다.

## 현재 범위

중앙 서버·운영자 UI·공급/적재 API 시뮬레이터와 읽기 전용 공급 재고 브리지를 구현한다.
실제 JetBot의 외부 요청 실행·영속 outbox·구역 진입 제어·적재 결과 연결은 후속 작업이다.
원본 JetBot 파일과 8890 서버를 이 프로젝트가 수정·재시작하지 않는다.
