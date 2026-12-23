#!/bin/sh
# 사용법: JETBOT_URL=http://젯봇IP:8890 sh start_pi.sh
cd "$(dirname "$0")/agv-central" || exit 1
if [ -z "$JETBOT_URL" ]; then echo "JETBOT_URL=http://젯봇IP:8890 을 앞에 붙여 실행하세요"; exit 1; fi
if [ ! -s data/live/jetbot-key.txt ]; then echo "data/live/jetbot-key.txt 에 젯봇 관리자 키를 먼저 저장하세요"; exit 1; fi
umask 077
sh ../stop_pi.sh   # 이미 켜져 있으면 끄고 새로 켬 (두 개가 되면 작업이 계속 멈춤)
sleep 1
.venv/bin/python server.py --host 0.0.0.0 --port 8900 --data-dir data/live > data/live/central.log 2>&1 &
echo $! > data/live/central.pid
sleep 4
.venv/bin/python jetbot_supplier.py --data-dir data/live --destination orange --jetbot-url "$JETBOT_URL" --jetbot-key-file data/live/jetbot-key.txt > data/live/supplier.log 2>&1 &
echo $! > data/live/supplier.pid
# 12/23: 실제 쌓기 로봇 연결 (전에는 가짜 쌓기 simulator.py). 주소가 다르면 앞에 COLLECTOR_URL=http://쌓기젯봇IP:8080 을 붙여 실행
# 쌓기 앱의 CUBE_CONTROL_TOKEN 값은 data/live/cube-token.txt 에 저장
COLLECTOR_URL="${COLLECTOR_URL:-http://70.12.224.244:8080}"
: > data/live/collector.log
set --
if [ -s data/live/cube-token.txt ]; then
  set -- "--app-token=$(tr -d ' \r\n' < data/live/cube-token.txt)"
else
  echo "주의: data/live/cube-token.txt 가 없어 쌓기 앱이 명령을 거절할 수 있습니다" | tee -a data/live/collector.log
fi
.venv/bin/python -u collector_bridge.py --app "$COLLECTOR_URL" "$@" --data-dir data/live >> data/live/collector.log 2>&1 &
echo $! > data/live/collector.pid
echo "실행됨: 운영 화면 http://$(hostname -I | cut -d' ' -f1):8900"
