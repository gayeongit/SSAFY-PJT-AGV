"""Separate supplier/collector API simulator; never imports motor/servo code."""
import argparse
import json
import time
import uuid
from pathlib import Path

from dispatch.client import APIError, Client


class Simulator:
    def __init__(self, client, role, state_path, loss_slot=None):
        self.api, self.role, self.path, self.loss_slot = client, role, Path(state_path), loss_slot
        self.state = json.loads(self.path.read_text()) if self.path.exists() else dict(session=None, seq=0, pending=None, lost_once=False)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state), encoding='utf-8')
        tmp.replace(self.path)

    def connect(self):
        if self.state['session'] is None:
            self.state['session'] = self.api.call('/robots/me/session', {})['session']
            self.state['seq'] = 0
            self.save()
        self.beat()

    def beat(self):
        self.state['seq'] += 1
        self.save()
        self.api.call('/robots/me/status', dict(session=self.state['session'], seq=self.state['seq'],
                      ready=True, mode='simulation', reason='API 시뮬레이터 준비 완료'), 'PUT')

    def report(self, kind, **fields):
        pending = dict(event_id=uuid.uuid4().hex, session=self.state['session'], kind=kind, **fields)
        self.state['pending'] = pending
        self.save()  # ACK loss must never regenerate the event ID.
        self.flush()

    def flush(self):
        if self.state['pending']:
            self.api.call('/robots/me/events', self.state['pending'])
            self.state['pending'] = None
            self.save()

    def zone(self, jid, action):
        z = self.api.call('/robots/me/zone/acquire', dict(job_id=jid))
        if z['state'] == 'granted':
            self.api.call('/robots/me/zone/enter', dict(token=z['token']))
        action(z['token'])
        self.api.call('/robots/me/zone/exit', dict(token=z['token'], exit_confirmed=True))

    def tick(self):
        self.beat()
        self.flush()
        # Recover a successfully reported action with a lost exit ACK using the same zone grant.
        snap = self.api.call('/state')
        zone = snap['zone']
        command = self.api.call('/robots/me/commands')
        j, candidates = command['job'], command['candidates']
        if not j:
            return
        if zone['owner'] == self.role and not zone['review']:
            action_committed = (not any(u['state'] == 'supplier_carry' for u in j['units']) if self.role == 'supplier'
                                else any(u['state'] == 'collector_carry' for u in j['units']))
            if action_committed:
                z = self.api.call('/robots/me/zone/acquire', dict(job_id=j['id']))
                self.api.call('/robots/me/zone/exit', dict(token=z['token'], exit_confirmed=True))
        if not candidates:
            return
        u = candidates[0]
        fields = dict(job_id=j['id'], slot=u['slot'], attempt=u['attempt'])
        if self.role == 'supplier':
            if u['state'] == 'demand':
                self.report('pick', **fields)
            else:
                self.zone(j['id'], lambda token: self.report('drop', zone_token=token, **fields))
        else:
            if u['state'] == 'handoff':
                self.api.call('/robots/me/reserve', fields)
                self.zone(j['id'], lambda token: self.report('collect', zone_token=token, **fields))
            elif u['slot'] == self.loss_slot and not self.state['lost_once']:
                self.state['lost_once'] = True
                self.save()
                self.report('loss', **fields)
            else:
                self.report('stack', stable_confirmed=True, **fields)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('role', choices=['supplier', 'collector'])
    p.add_argument('--url', default='http://127.0.0.1:8900')
    p.add_argument('--data-dir', default=str(Path(__file__).parent/'data'))
    p.add_argument('--interval', type=float, default=1)
    p.add_argument('--seed-stock', action='store_true', help='모의 공급 재고가 미설정일 때만 빨강3/파랑3/초록2 초기화')
    p.add_argument('--loss-slot', type=int, choices=range(9), help='해당 목표 위치의 첫 운반에 낙하 1회(테스트 도구 전용)')
    p.add_argument('--restock', help='공급 측 모의 재고 추가 예: green=1. 실행 후 종료')
    args = p.parse_args()
    if args.interval < .1:
        p.error('interval must be >= 0.1 seconds')
    data = Path(args.data_dir)
    keys = json.loads((data/'credentials.json').read_text())
    sim = Simulator(Client(args.url, keys[args.role]), args.role, data/(args.role+'-simulator.json'), args.loss_slot)
    if args.restock:
        if args.role != 'supplier' or not sim.state['session']:
            p.error('공급 시뮬레이터를 먼저 실행하세요.')
        c, qty = args.restock.split('=')
        sim.report('restock', color=c, quantity=int(qty))
        print('보충 보고 완료. 자동 재개하지 않습니다.')
        return
    sim.connect()
    if args.role == 'supplier':
        snap = sim.api.call('/state')
        if not snap['destination']:
            sim.api.call('/supplier/config', {'destination':'handoff-orange'}, 'PUT')
        if not snap['stock']['updated_at'] and (snap['stock']['initialized'] or args.seed_stock):
            counts = snap['stock']['counts'] if snap['stock']['initialized'] else dict(red=3, blue=3, green=2)
            sim.api.call('/supplier/stock', dict(session=sim.state['session'], seq=snap['stock']['source_seq']+1,
                         needs_check=False, counts=counts), 'PUT')
    print(args.role+' API simulator running; no hardware connected', flush=True)
    try:
        while True:
            try:
                sim.tick()
            except APIError as exc:
                # Conflict means wait; a rejected physical event stays in the durable outbox.
                print('WAIT '+str(exc), flush=True)
            except (OSError, ValueError) as exc:
                print('NETWORK/STATE '+str(exc), flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print('시뮬레이터 종료. 서버는 연결 만료 후 준비를 해제하며 구역을 자동 해제하지 않습니다.')


if __name__ == '__main__':
    main()
