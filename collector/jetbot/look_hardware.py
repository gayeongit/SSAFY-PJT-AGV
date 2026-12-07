"""Access the installed JETANK driver and the joystick's shared Linux locks."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import sys
import time


def jetank_directory():
    for root in (Path('/workspace/JETANK'), Path('/home/jetbot/JETANK')):
        if (root / 'servo_bus.py').is_file():
            return root
    raise RuntimeError('JETANK 관절 드라이버를 찾지 못했습니다.')


def acquire_lock(path):
    # On the host these existing files belong to root. flock on local ext4
    # needs an open descriptor, not write access to the file contents.
    lock = path.open('rb')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    return lock


@contextmanager
def chassis_ownership():
    try:
        lock = acquire_lock(jetank_directory() / 'joystick_drive.lock')
    except BlockingIOError:
        raise RuntimeError('다른 주행 제어가 사용 중입니다.')
    with lock:
        yield


def new_servo_bus(write_ids):
    root = jetank_directory()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from servo_bus import ServoBus, REPLY_TIMEOUT_MS
    from SCSCtrl.scservo_sdk import PacketHandler, PortHandler

    class SharedServoBus(ServoBus):
        # Same serial parameters and register checks as the installed driver.
        # Its original open() requires append permission on the lock file.
        def open(self):
            try:
                self.lockfile = acquire_lock(root / 'servo_bus.lock')
                self.port = PortHandler('/dev/ttyTHS1')
                self.packet = PacketHandler(1)
                if not self.port.openPort() or not self.port.setBaudRate(1000000):
                    raise RuntimeError('관절 통신 포트를 열지 못했습니다.')
                self.port.ser.write_timeout = 0.1
                self.port.getCurrentTime = lambda: time.monotonic() * 1000.0
                self.port.setPacketTimeout = lambda length: self.port.setPacketTimeoutMillis(REPLY_TIMEOUT_MS)
            except BlockingIOError:
                self.close()
                raise RuntimeError('다른 관절 제어가 사용 중입니다.')
            except BaseException:
                self.close()
                raise

    return SharedServoBus(write_ids)


def new_pan_bus():
    return new_servo_bus((1,))


def new_warehouse_bus():
    return new_servo_bus((1, 5))
