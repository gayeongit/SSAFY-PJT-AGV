"""Central API/UI. No JetBot imports and no hardware actions on startup."""
import argparse
import os
from pathlib import Path

import uvicorn
from dispatch.app import create_app

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8900)
    p.add_argument('--data-dir', default=str(Path(__file__).parent/'data'))
    p.add_argument('--state-max-age', type=float, default=15, help='개발용 연결 판정 기준(초). 실장비 실측 후 조정')
    args = p.parse_args()
    if args.state_max_age <= 0:
        p.error('state-max-age must be positive')
    os.umask(0o077)
    app = create_app(args.data_dir, args.state_max_age)
    print('Credential file: '+str(Path(args.data_dir)/'credentials.json'), flush=True)
    uvicorn.run(app, host=args.host, port=args.port)
