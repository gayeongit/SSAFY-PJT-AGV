"""Read-only JetBot stock bridge. Never calls any JetBot POST endpoint."""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from dispatch.client import APIError, Client


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jetbot-url', default='http://70.12.230.131:8890')
    p.add_argument('--central-url', default='http://127.0.0.1:8900')
    p.add_argument('--destination', required=True, help='공급 UI에서 설정한 목적지 색 칸 ID')
    p.add_argument('--data-dir', default=str(Path(__file__).parent/'data/live'))
    args = p.parse_args()
    key = os.environ.get('JETBOT_ADMIN_KEY')
    if not key:
        p.error('JETBOT_ADMIN_KEY 환경 변수를 설정하세요. 비밀번호를 명령행 인자로 넘기지 않습니다.')
    data = Path(args.data_dir)
    central = Client(args.central_url, json.loads((data/'credentials.json').read_text())['supplier'])
    session = central.call('/robots/me/session', {})['session']
    central.call('/supplier/config', dict(destination=args.destination), 'PUT')
    seq = 0
    print('Read-only stock bridge; JetBot motion commands are disabled.', flush=True)
    try:
        while True:
            seq += 1
            try:
                request = urllib.request.Request(args.jetbot_url.rstrip('/')+'/api/state', headers={'Authorization':'Bearer '+key})
                with urllib.request.urlopen(request, timeout=5) as res:
                    jet = json.load(res)
                destination = jet['stations'].get(args.destination)
                if not destination or destination['role'] != 'dropoff':
                    raise ValueError('공급 측 목적지가 내려놓기용 칸으로 설정되지 않았습니다.')
                sources = [v for k,v in jet['stations'].items() if v['role']=='pickup' and k!=args.destination]
                counts = {c:sum(v['inventory'][c] for v in sources) for c in ('red','blue','green')}
                central.call('/robots/me/status',dict(session=session, seq=seq, ready=False, mode='inventory_only',
                    reason='재고 조회만 연결 · 실물 작업 실행 어댑터 미연결'), 'PUT')
                central.call('/supplier/stock',dict(session=session,seq=seq,counts=counts,
                    needs_check=any(v.get('needs_check') for v in sources)), 'PUT')
            except (APIError,OSError,ValueError,KeyError) as exc:
                print('동기화 대기: '+str(exc), flush=True)
            time.sleep(2)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
