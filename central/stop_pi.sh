#!/bin/sh
cd "$(dirname "$0")/agv-central" || exit 1
for name in collector supplier central; do
  if [ -f data/live/$name.pid ]; then kill "$(cat data/live/$name.pid)" 2>/dev/null; rm -f data/live/$name.pid; echo "$name 정지"; fi
done
# 두 번 켜서 pid 파일에 안 남은 것까지 정리
for cmd in "simulator.py collector --data-dir data/live" "collector_bridge.py --app" "jetbot_supplier.py --data-dir data/live" "server.py --host 0.0.0.0 --port 8900"; do
  pkill -f "$cmd" 2>/dev/null && echo "남아 있던 $cmd 정지"
done
exit 0
