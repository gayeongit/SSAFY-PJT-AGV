# AGV 통합 실행 가이드 (2026-11-27 최신)

## 구성
- jetbot_agv/ : 젯봇(AGV)용 서버. JETANK 기본 이미지(Python 3.6, jetbot, SCSCtrl, OpenCV)에서 실행
- raspberrypi_central/ : 라즈베리파이 중앙 서버 (Python 3.10 이상, FastAPI)
- 빠진 것: 실행 데이터, DB, 관리자/연결 키 (첫 실행 때 새로 생성됨), 가상환경(.venv)

## 1. 젯봇
1. jetbot_agv 폴더를 젯봇에 복사 (예: /workspace/jetbot_agv)
2. 카메라나 서보를 쓰는 다른 노트북/서버를 모두 종료
3. 실행:  sh run_jetbot.sh
   (계속 켜두기:  nohup sh run_jetbot.sh > jetbot.log 2>&1 &)
4. 브라우저에서 http://젯봇IP:8890 접속
   관리자 키: jetank_dispatch/data/admin-key.txt (첫 실행 때 생성)
5. 첫 설정 순서
   칸별 역할·재고 저장 -> 실제 출발 칸 적용 -> 순환 방향 선택 -> 자세 초기화
   -> 로봇을 주황 칸에 두고 테두리 자동 등록 -> 놓기 자리 수 1칸(중앙)
6. 주의: config/pick.json 의 팔·카메라 보정값은 기존 로봇 기준입니다.
   다른 로봇에서는 집기 거리와 놓기 위치를 한 번씩 확인하세요.

## 2. 라즈베리파이
1. raspberrypi_central 폴더를 복사 (예: /home/pi/raspberrypi_central)
2. 설치 (최초 1회):  sh install_pi.sh
3. 젯봇 관리자 키(젯봇의 jetank_dispatch/data/admin-key.txt 내용)를
   agv-central/data/live/jetbot-key.txt 에 한 줄로 저장
4. 실행:  JETBOT_URL=http://젯봇IP:8890 sh start_pi.sh
   - 중앙 서버(8900), 공급 젯봇 연결, 적재 젯봇 연결 3개가 함께 켜짐 (이미 켜져 있으면 끄고 새로 켬)
   - 적재 젯봇 주소가 다르면 앞에 COLLECTOR_URL=http://적재젯봇IP:8080 을 붙임. 적재 앱의 Listen 이 켜져 있어야 준비됨
   - 로그: agv-central/data/live/*.log
5. 운영 화면: http://라즈베리파이IP:8900
   운영자 키: agv-central/data/live/credentials.json 의 operator 값
6. 정지:  sh stop_pi.sh
7. 부팅 때 자동 실행하려면 systemd/ 폴더의 서비스 파일을 참고
   (젯봇 IP가 70.12.230.131 이 아니면 연결 프로그램 줄에 --jetbot-url http://젯봇IP:8890 추가)

## 3. 동작 확인 (선택)
- 젯봇:  cd jetank_dispatch && python3 -m unittest discover -s tests
  139개 중 test_source_parity 1개 오류는 원래 있던 것
- 라즈베리파이:  cd agv-central && .venv/bin/python -m pip install -r requirements-dev.txt && .venv/bin/python -m pytest -q
  98개 통과

## 4. 알려진 문제 (11/27 통합 시뮬레이션)
1. 놓기 칸에 블록이 남아 있어도 다음 블록을 배달함 -> 1칸 모드에서는 놓을 때마다 사람이 블록을 치워야 함
2. 연결 프로그램이 꺼진 사이 놓은 결과가, 구역 복구 후에는 중앙에서 거절됨
3. 쌓기 측 통신이 끊기면 우리 AGV가 집는 도중 즉시 정지함
4. 한 바퀴 수거 실패 시 라즈베리파이 화면에 정지 이유가 '장비 연결·준비 해제'로 표시됨
