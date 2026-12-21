
## S1
정상 3블록 (2층): 1층 빨강·파랑, 2층 빨강
  요청 등록·시작: running
     0s 중앙 running | 0r:demand 1b:demand 3r:demand | 구역 비어있음 | 
     0s 장비 supplier 준비 collector 준비
     0s 젯봇 idle
     2s 중앙 running | 0r:demand 1b:demand 3r:demand | 구역 supplier | 
     2s 젯봇 searching
    14s 젯봇 picking
    26s 월드 집게: red 블록 잡음 (오차 11mm)
    30s 중앙 running | 0r:supplier_carry 1b:demand 3r:demand | 구역 supplier | 
    30s 젯봇 picking 운반중
    34s 젯봇 transporting 운반중
    70s 젯봇 placing 운반중
    76s 중앙 running | 0r:handoff 1b:demand 3r:demand | 구역 supplier | 
    76s 젯봇 placing
    76s 월드 집게: red 블록 내려놓음 (놓기 칸 안)
    80s 중앙 running | 0r:collector_carry 1b:demand 3r:demand | 구역 비어있음 | 
    80s 젯봇 completed
    82s 중앙 running | 0r:placed 1b:demand 3r:demand | 구역 supplier | 
    82s 젯봇 searching
    82s 월드 놓기 칸 블록 1개 치움 (쌓기 측이 가져감)
   122s 젯봇 picking
   134s 월드 집게: blue 블록 잡음 (오차 13mm)
   138s 중앙 running | 0r:placed 1b:supplier_carry 3r:demand | 구역 supplier | 
   138s 젯봇 picking 운반중
   142s 젯봇 transporting 운반중
   151s 젯봇 placing 운반중
   155s 월드 집게: blue 블록 내려놓음 (놓기 칸 안)
   157s 중앙 running | 0r:placed 1b:handoff 3r:demand | 구역 supplier | 
   157s 젯봇 placing
   161s 중앙 running | 0r:placed 1b:collector_carry 3r:demand | 구역 비어있음 | 
   161s 젯봇 completed
   161s 월드 놓기 칸 블록 1개 치움 (쌓기 측이 가져감)
   163s 중앙 running | 0r:placed 1b:placed 3r:demand | 구역 supplier | 
   163s 젯봇 searching
   191s 젯봇 picking
   203s 월드 집게: red 블록 잡음 (오차 12mm)
   207s 중앙 running | 0r:placed 1b:placed 3r:supplier_carry | 구역 supplier | 
   207s 젯봇 picking 운반중
   211s 젯봇 transporting 운반중
   231s 젯봇 placing 운반중
   237s 중앙 running | 0r:placed 1b:placed 3r:handoff | 구역 supplier | 
   237s 젯봇 placing
   237s 월드 집게: red 블록 내려놓음 (놓기 칸 안)
   241s 중앙 running | 0r:placed 1b:placed 3r:handoff | 구역 비어있음 | 
   241s 젯봇 completed
   243s 중앙 completed | 0r:placed 1b:placed 3r:placed | 구역 비어있음 | 양쪽 작업 삭제 완료
   243s 젯봇 idle
   243s 월드 놓기 칸 블록 1개 치움 (쌓기 측이 가져감)
  => 통과 완료

## S2
집기 1회 실패 후 재시도: 빨강 1개, 첫 집기에서 블록이 미끄러짐
  요청 등록·시작: running
     0s 중앙 running | 0r:demand | 구역 비어있음 | 
     0s 장비 supplier 준비 collector 준비
     0s 젯봇 idle
     2s 중앙 running | 0r:demand | 구역 supplier | 
     2s 젯봇 searching
    14s 젯봇 picking
    26s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 0회)
    36s 월드 집게: red 블록 잡음 (오차 11mm)
    40s 중앙 running | 0r:supplier_carry | 구역 supplier | 
    40s 젯봇 picking 운반중
    44s 젯봇 transporting 운반중
    80s 젯봇 placing 운반중
    86s 중앙 running | 0r:handoff | 구역 supplier | 
    86s 젯봇 placing
    86s 월드 집게: red 블록 내려놓음 (놓기 칸 안)
    90s 중앙 running | 0r:collector_carry | 구역 비어있음 | 
    90s 젯봇 completed
    92s 중앙 completed | 0r:placed | 구역 비어있음 | 양쪽 작업 삭제 완료
    92s 젯봇 idle
    92s 월드 놓기 칸 블록 1개 치움 (쌓기 측이 가져감)
  => 통과 재시도 후 완료

## S3
운반 중 연결 프로그램이 25초 꺼졌다가 다시 켜짐: 빨강 1개
  요청 등록·시작: running
     0s 중앙 running | 0r:demand | 구역 비어있음 | 
     0s 장비 supplier 준비 collector 준비
     0s 젯봇 idle
     2s 중앙 running | 0r:demand | 구역 supplier | 
     2s 젯봇 searching
    14s 젯봇 picking
    26s 월드 집게: red 블록 잡음 (오차 11mm)
    30s 중앙 running | 0r:supplier_carry | 구역 supplier | 
    30s 젯봇 picking 운반중
    30s 월드 설정: 쌓기 측 정상 · 연결 프로그램 꺼짐
    34s 젯봇 transporting 운반중
    40s 젯봇 stopped 운반중 · 작업이 정지됐습니다. 운반 중이면 물건 상태를 확인하세요
    46s 중앙 paused | 0r:supplier_carry | 구역 supplier(현장확인 필요) | 장비 연결 만료 · 상태 재확인 후 재개 필요
    46s 장비 supplier 미준비:실제 JetBot 연결 collector 준비
    56s 월드 설정: 쌓기 측 정상 · 연결 프로그램 켜짐
  운영자(중앙): 재개 → 인계 구역의 퇴장·점유 상태를 확인하세요.
    59s 장비 supplier 준비 collector 준비
  운영자(중앙): 재개 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  운영자(중앙): 재개 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  운영자(중앙): 재개 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  운영자(중앙): 재개 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  => 실패 재개해도 풀리지 않음 (교착): 인계 구역의 퇴장·점유 상태를 확인하세요. · 운영자 조작 중앙 재개 5회

## S4
블록이 없어 한 바퀴 실패: 빨강 1개 요청, 맵에서 빨강 블록을 모두 치움
  요청 등록·시작: running
     0s 중앙 running | 0r:demand | 구역 비어있음 | 
     0s 장비 supplier 준비 collector 준비
     0s 젯봇 idle
     2s 중앙 running | 0r:demand | 구역 supplier | 
     2s 젯봇 searching
    14s 젯봇 picking
    20s 젯봇 searching
    36s 젯봇 picking
    42s 젯봇 searching
    62s 젯봇 error · 현재 단계의 물건을 한 바퀴 동안 수거하지 못해 작업을 정지했습니다.
출발 칸(주황)으로 돌아와 정지했습니다.
남은 요청: 1순위 · 빨강 1개
다음 순위로 넘어가지 않으며, 완료 수량과 재고는 유지됩니다.
수거 칸의 재고와 블록 위치를 확인한 뒤 ‘멈춘 작업 이어서 시작’을 눌러주세요.
    64s 중앙 paused | 0r:demand | 구역 supplier(현장확인 필요) | 장비 연결·준비 해제 · 재확인 후 재개 필요
    64s 장비 supplier 미준비:공급 실패 후 출발 위치·준비 재확인 필요 collector 준비
  중앙 표시 이유: 장비 연결·준비 해제 · 재확인 후 재개 필요
  젯봇 실제 이유: 현재 단계의 물건을 한 바퀴 동안 수거하지 못해 작업을 정지했습니다.
출발 칸(주황)으로 돌아와 정지했습니다.
남은 요청: 1순위 · 빨강 1개
다음 순위로 넘어가지 않으며, 완료 수량과 재고는 유지됩니다.
수거 칸의 재고와 블록 위치를 확인한 뒤 ‘멈춘 작업 이어서 시작’을 눌러주세요.
  => 실패 이유가 다름

## S5
집는 도중 쌓기 측 통신 끊김 (20초 뒤 복구): 빨강 1개
  요청 등록·시작: running
     0s 중앙 running | 0r:demand | 구역 비어있음 | 
     0s 장비 supplier 준비 collector 준비
     0s 젯봇 idle
     1s 중앙 running | 0r:demand | 구역 supplier | 
     1s 젯봇 preparing
     2s 젯봇 searching
    13s 젯봇 picking
    13s 월드 설정: 쌓기 측 통신 끊김 · 연결 프로그램 켜짐
    25s 월드 집게: red 블록 잡음 (오차 14mm)
    29s 중앙 paused | 0r:demand | 구역 supplier(현장확인 필요) | 장비 연결 만료 · 상태 재확인 후 재개 필요
    29s 장비 supplier 준비 collector 미준비:API 시뮬레이터 준비 완료
    29s 젯봇 stopped 운반중 · 작업이 정지됐습니다. 운반 중이면 물건 상태를 확인하세요
    31s 중앙 paused | 0r:supplier_carry | 구역 supplier(현장확인 필요) | 장비 연결 만료 · 상태 재확인 후 재개 필요
    31s 장비 supplier 미준비:실제 물건 상태 확인 필요 collector 미준비:API 시뮬레이터 준비 완료
  끊긴 동안 결과: 젯봇 stopped · 블록 잡았거나 놓음
    33s 월드 설정: 쌓기 측 정상 · 연결 프로그램 켜짐
  운영자: 젯봇 물건 상태 확인 필요 (실물 확인이 필요한 단계라 자동으로 하지 않음)
  => 실패 실물 확인 없이는 진행 불가 · 운영자 조작 막힘 1회 · 집기 동작은 끝까지 마침

## S6
쌓기 측이 느림 (연결 유지, 150초 동안 수거 안 함): 1층 빨강·파랑
  요청 등록·시작: running
     0s 중앙 running | 0r:demand 1b:demand | 구역 비어있음 | 
     0s 장비 supplier 준비 collector 준비
     0s 젯봇 idle
     2s 중앙 running | 0r:demand 1b:demand | 구역 supplier | 
     2s 젯봇 searching
    14s 젯봇 picking
    26s 월드 집게: red 블록 잡음 (오차 11mm)
    30s 중앙 running | 0r:supplier_carry 1b:demand | 구역 supplier | 
    30s 젯봇 picking 운반중
    34s 젯봇 transporting 운반중
    70s 젯봇 placing 운반중
    76s 중앙 running | 0r:handoff 1b:demand | 구역 supplier | 
    76s 젯봇 placing
    76s 월드 집게: red 블록 내려놓음 (놓기 칸 안)
    80s 중앙 running | 0r:handoff 1b:demand | 구역 비어있음 | 
    80s 젯봇 completed
    82s 중앙 running | 0r:handoff 1b:demand | 구역 supplier | 
    82s 젯봇 searching
   122s 젯봇 picking
   134s 월드 집게: blue 블록 잡음 (오차 13mm)
   138s 중앙 running | 0r:handoff 1b:supplier_carry | 구역 supplier | 
   138s 젯봇 picking 운반중
   142s 젯봇 transporting 운반중
   151s 젯봇 placing 운반중
   157s 중앙 running | 0r:handoff 1b:handoff | 구역 supplier | 
   157s 젯봇 placing
   157s 월드 집게: blue 블록 내려놓음 (놓기 칸 안)
   161s 중앙 running | 0r:handoff 1b:handoff | 구역 비어있음 | 
   161s 젯봇 completed
  첫 블록이 놓기 칸에 있는 동안 두 번째 블록 운반: 있었음
   227s 월드 설정: 쌓기 측 정상 · 연결 프로그램 켜짐
   229s 중앙 running | 0r:placed 1b:handoff | 구역 비어있음 | 
   229s 월드 놓기 칸 블록 2개 치움 (쌓기 측이 가져감)
   231s 중앙 completed | 0r:placed 1b:placed | 구역 비어있음 | 작업 완료 · 자동 정리 대기
  => 실패 완료 · 운영자 조작 없음 · 수거 전에 두 번째 블록을 가져옴

## S7
실패한 작업을 종료하고 새 작업 시작 (사용자 보고): 빨강 1개 요청이 한 바퀴 실패 → 종료 → 파랑 1개 새 요청
  요청 등록·시작: running
     0s 중앙 running | 0r:demand | 구역 비어있음 | 
     0s 장비 supplier 준비 collector 준비
     0s 젯봇 idle
     2s 중앙 running | 0r:demand | 구역 supplier | 
     2s 젯봇 searching
    14s 젯봇 picking
    26s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 19회)
    36s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 18회)
    42s 젯봇 searching
    60s 젯봇 picking
    72s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 17회)
    82s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 16회)
    90s 젯봇 searching
   110s 중앙 paused | 0r:demand | 구역 supplier(현장확인 필요) | 장비 연결·준비 해제 · 재확인 후 재개 필요
   110s 장비 supplier 미준비:공급 실패 후 출발 위치·준비 재확인 필요 collector 준비
   110s 젯봇 error · 현재 단계의 물건을 한 바퀴 동안 수거하지 못해 작업을 정지했습니다.
출발 칸(주황)으로 돌아와 정지했습니다.
남은 요청: 1순위 · 빨강 1개
다음 순위로 넘어가지 않으며, 완료 수량과 재고는 유지됩니다.
수거 칸의 재고와 블록 위치를 확인한 뒤 ‘멈춘 작업 이어서 시작’을 눌러주세요.
  운영자(중앙): 작업 종료 → ended
  => 실패 새 요청 등록 실패: 공급 재고가 최신인지 확인할 수 없습니다.


## S7
실패한 작업을 종료하고 새 작업 시작 (사용자 보고): 빨강 1개 요청이 한 바퀴 실패 → 종료 → 파랑 1개 새 요청
  요청 등록·시작: running
     0s 중앙 running | 0r:demand | 구역 비어있음 | 
     0s 장비 supplier 준비 collector 준비
     0s 젯봇 idle
     2s 중앙 running | 0r:demand | 구역 supplier | 
     2s 젯봇 searching
    14s 젯봇 picking
    26s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 19회)
    36s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 18회)
    42s 젯봇 searching
    60s 젯봇 picking
    72s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 17회)
    82s 월드 집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 16회)
    90s 젯봇 searching
   110s 중앙 paused | 0r:demand | 구역 supplier(현장확인 필요) | 장비 연결·준비 해제 · 재확인 후 재개 필요
   110s 장비 supplier 미준비:공급 실패 후 출발 위치·준비 재확인 필요 collector 준비
   110s 젯봇 error · 현재 단계의 물건을 한 바퀴 동안 수거하지 못해 작업을 정지했습니다.
출발 칸(주황)으로 돌아와 정지했습니다.
남은 요청: 1순위 · 빨강 1개
다음 순위로 넘어가지 않으며, 완료 수량과 재고는 유지됩니다.
수거 칸의 재고와 블록 위치를 확인한 뒤 ‘멈춘 작업 이어서 시작’을 눌러주세요.
  운영자(중앙): 작업 종료 → ended
  운영자(중앙): 새 요청 등록 → 공급 재고가 최신인지 확인할 수 없습니다.
  운영자(젯봇 화면): 출발 칸 orange 적용 · 완료
  운영자(중앙): 새 요청 등록 → 공급 재고가 최신인지 확인할 수 없습니다.
  운영자(젯봇 화면): 칸 재고 확인 후 저장 (blue,yellow) · 완료
  목록에 보이는 작업: ['a97c88bb:queued', '93fc28ca:ended'] · 시작 막힘 없음(또는 표시 기능 없음)
  운영자(중앙): 새 작업 시작 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  목록에 보이는 작업: ['a97c88bb:queued', '93fc28ca:ended'] · 시작 막힘 없음(또는 표시 기능 없음)
  운영자(중앙): 새 작업 시작 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  목록에 보이는 작업: ['a97c88bb:queued', '93fc28ca:ended'] · 시작 막힘 없음(또는 표시 기능 없음)
  운영자(중앙): 새 작업 시작 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  목록에 보이는 작업: ['a97c88bb:queued', '93fc28ca:ended'] · 시작 막힘 없음(또는 표시 기능 없음)
  운영자(중앙): 새 작업 시작 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  목록에 보이는 작업: ['a97c88bb:queued', '93fc28ca:ended'] · 시작 막힘 없음(또는 표시 기능 없음)
  운영자(중앙): 새 작업 시작 → 인계 구역의 퇴장·점유 상태를 확인하세요.
  => 실패 새 작업을 시작하지 못함 · 운영자 조작 젯봇 화면 2회, 중앙 시작 7회

