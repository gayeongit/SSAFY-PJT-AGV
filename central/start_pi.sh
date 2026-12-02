#!/bin/sh
# 사용법: JETBOT_URL=http://젯봇IP:8890 sh start_pi.sh
cd "$(dirname "$0")/agv-central" || exit 1
if [ -z "$JETBOT_URL" ]; then echo "JETBOT_URL=http://젯봇IP:8890 을 앞에 붙여 실행하세요"; exit 1; fi
if [ ! -s data/live/jetbot-key.txt ]; then echo "data/live/jetbot-key.txt 에 젯봇 관리자 키를 먼저 저장하세요"; exit 1; fi
umask 077
.venv/bin/python server.py --host 0.0.0.0 --port 8900 --data-dir data/live > data/live/central.log 2>&1 &
echo $! > data/live/central.pid
sleep 4
.venv/bin/python jetbot_supplier.py --data-dir data/live --destination orange --jetbot-url "$JETBOT_URL" --jetbot-key-file data/live/jetbot-key.txt > data/live/supplier.log 2>&1 &
echo $! > data/live/supplier.pid
.venv/bin/python simulator.py collector --data-dir data/live > data/live/collector.log 2>&1 &
echo $! > data/live/collector.pid
echo "실행됨: 운영 화면 http://$(hostname -I | cut -d' ' -f1):8900"
