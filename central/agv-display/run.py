"""AGV 적재 LCD 화면 (QML 프로토타입).

  python run.py                         데모 (서버 없이 가짜 작업이 돌아감)
  python run.py --live                  시뮬레이터/라즈베리파이 서버에 붙기 (127.0.0.1:8900)
  python run.py --live --url http://라즈베리파이IP:8900 --key 운영자키
  python run.py --fullscreen            LCD 전체 화면

운영자 키는 --key 로 주거나, 비우면 저장소의 sim/logs/keys.json (시뮬레이터 키)을 찾아서 읽는다.
"""
import argparse
import json
import sys
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication, QSurfaceFormat
from PySide6.QtQml import QQmlApplicationEngine

HERE = Path(__file__).resolve().parent


def find_key():
    # 저장소 안(central/agv-display)이면 저장소의 sim/logs/keys.json (시뮬레이터가 켤 때마다 새로 씀)
    for p in (HERE.parent.parent / 'sim' / 'logs' / 'keys.json',
              HERE.parent / 'SSAFY-PJT-AGV' / 'sim' / 'logs' / 'keys.json',
              HERE.parent.parent / 'SSAFY-PJT-AGV' / 'sim' / 'logs' / 'keys.json',
              HERE.parent / 'sim' / 'logs' / 'keys.json'):
        try:
            return json.loads(p.read_text(encoding='utf-8'))['operator']
        except (OSError, ValueError, KeyError):
            pass
    return ''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--live', action='store_true', help='실제 서버에 붙기 (없으면 데모)')
    p.add_argument('--url', default='http://127.0.0.1:8900')
    p.add_argument('--key', default='')
    p.add_argument('--fullscreen', action='store_true')
    p.add_argument('--idle', type=int, default=120, help='터치 없이 이 시간(초)이 지나면 대기 화면')
    args = p.parse_args()

    # 4x 멀티샘플링: 아이콘·블록 모서리·트랙 같은 도형 선이 계단처럼 깨지지 않게
    fmt = QSurfaceFormat()
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QGuiApplication(sys.argv)
    for f in sorted((HERE / 'fonts').glob('*.otf')):
        QFontDatabase.addApplicationFont(str(f))
    app.setFont(QFont('Pretendard', 14))

    engine = QQmlApplicationEngine()
    engine.setInitialProperties(dict(
        appMode='live' if args.live else 'demo', serverUrl=args.url.rstrip('/'),
        apiKey=args.key or (find_key() if args.live else ''),
        appFullscreen=args.fullscreen, idleSeconds=args.idle))
    engine.load(QUrl.fromLocalFile(str(HERE / 'main.qml')))
    if not engine.rootObjects():
        sys.exit(1)
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
