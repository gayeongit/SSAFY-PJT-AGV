# -*- coding: utf-8 -*-
"""쌓기 AGV 시뮬레이터 (실제 agv-central/simulator.py 의 Simulator 를 그대로 쓰고, 동작 모드만 바꿀 수 있게 감쌈).
모드는 control.json 의 "collector" 값:
  normal  : 원래 시뮬레이터 그대로 (인계 3초 뒤 수거·적재)
  hold    : 연결은 유지(준비 완료 보고)하지만 수거하지 않음  -> '쌓기 측이 느림'
  offline : 아무 보고도 안 함                                -> '쌓기 측 통신 끊김'"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def mode(control):
    try:
        return json.load(open(control, encoding='utf-8')).get('collector', 'normal')
    except Exception:
        return 'normal'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pi', required=True, help='agv-central 폴더')
    p.add_argument('--url', default='http://127.0.0.1:8900')
    p.add_argument('--data-dir', required=True)
    p.add_argument('--control', required=True)
    args = p.parse_args()
    sys.path.insert(0, args.pi)
    from dispatch.client import APIError, Client
    from simulator import Simulator
    data = Path(args.data_dir)
    keys = json.loads((data / 'credentials.json').read_text())
    sim = Simulator(Client(args.url, keys['collector']), 'collector', data / 'collector-simulator.json')
    sim.connect()
    print('collector API simulator running (mode switchable)', flush=True)
    last = None
    while True:
        m = mode(args.control)
        if m != last:
            print('MODE ' + m, flush=True)
            last = m
        try:
            if m == 'normal':
                sim.tick()
            elif m == 'hold':
                sim.beat()
        except APIError as exc:
            print('WAIT ' + str(exc), flush=True)
        except (OSError, ValueError) as exc:
            print('NETWORK/STATE ' + str(exc), flush=True)
        time.sleep(1)


if __name__ == '__main__':
    main()
