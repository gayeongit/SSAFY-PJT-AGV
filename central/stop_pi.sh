#!/bin/sh
cd "$(dirname "$0")/agv-central" || exit 1
for name in collector supplier central; do
  if [ -f data/live/$name.pid ]; then kill "$(cat data/live/$name.pid)" 2>/dev/null; rm -f data/live/$name.pid; echo "$name 정지"; fi
done
