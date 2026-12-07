"""Notebook and command-line client for grabbing, lifting and warehouse alignment."""
import argparse
import json
import math
import re
import time
import uuid
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler


DEFAULT_LIFT_HEIGHT_MM = 50


class GrabError(RuntimeError):
    def __init__(self, response):
        self.response = response
        self.code = response.get('code')
        self.details = response.get('details', {})
        super().__init__(response.get('error', 'Grab request failed'))


def _post(base_url, path, payload):
    base_url = base_url.rstrip('/')
    opener = build_opener(ProxyHandler({}))
    with opener.open(base_url + '/', timeout=5) as response:
        html = response.read().decode('utf-8')
    token = re.search(r"['\"]X-Cube-Control['\"]\s*:\s*['\"]([^'\"]+)", html)
    if token is None:
        raise RuntimeError('Could not read the control token; refresh/restart the app')
    request = Request(base_url + path, data=json.dumps(payload).encode('utf-8'),
                      headers={'Content-Type': 'application/json', 'X-Cube-Control': token.group(1)})
    try:
        with opener.open(request, timeout=60) as response:
            result = json.load(response)
            result['request_id'] = payload['request_id']
            return result
    except HTTPError as exc:
        error = json.load(exc)
        error['request_id'] = payload['request_id']
        raise GrabError(error)
    except OSError as exc:
        raise RuntimeError('Request outcome unknown. Check status before retrying; request_id=' + payload['request_id']) from exc


def _read_status(base_url, path):
    with build_opener(ProxyHandler({})).open(base_url.rstrip('/') + path, timeout=5) as response:
        return json.load(response)


def grab(color, preview=False, request_id=None, base_url='http://127.0.0.1:8080',
         allow_reposition=True, auto_lift=False):
    """Preview or grasp the nearest cube of the selected color (r, g or b).

    Full color names also work. Poll status() for completion.
    Keep the request ID, color and reposition option unchanged when retrying
    an execution request. A preview only reads the camera. Enable auto_lift
    to use the active warehouse view and lift to the saved height after contact.
    """
    if not isinstance(allow_reposition, bool):
        raise ValueError('allow_reposition must be a boolean')
    if not isinstance(auto_lift, bool):
        raise ValueError('auto_lift must be a boolean')
    payload = {'color': color, 'mode': 'preview' if preview else 'execute',
               'request_id': request_id or uuid.uuid4().hex}
    if not preview:
        payload['allow_reposition'] = allow_reposition
    if auto_lift:
        payload['auto_lift'] = True
    return _post(base_url, '/api/grab', payload)


def lift_held(height_mm=DEFAULT_LIFT_HEIGHT_MM, preview=True, request_id=None,
              base_url='http://127.0.0.1:8080', max_pitch_change_deg=None):
    """Plan a vertical rise from the current grip. Pass preview=False to move.

    Execute only after observing that the powered gripper is holding the cube.
    Use status() to follow the returned job.
    """
    if not isinstance(preview, bool):
        raise ValueError('preview must be a boolean')
    if (isinstance(height_mm, bool) or not isinstance(height_mm, (int, float))
            or not math.isfinite(height_mm) or height_mm <= 0):
        raise ValueError('height_mm must be a finite positive number')
    payload = {'action': 'lift_held', 'mode': 'preview' if preview else 'execute',
               'lift_height_mm': height_mm, 'request_id': request_id or uuid.uuid4().hex}
    if max_pitch_change_deg is not None:
        if (type(max_pitch_change_deg) not in (int, float)
                or not math.isfinite(max_pitch_change_deg)
                or not 0 < max_pitch_change_deg <= 30.):
            raise ValueError('max_pitch_change_deg must be in (0, 30]')
        payload['max_pitch_change_deg'] = max_pitch_change_deg
    if not preview:
        payload['confirm_grasp'] = True
    return _post(base_url, '/api/grab', payload)


def lift_saved(preview=True, request_id=None, base_url='http://127.0.0.1:8080'):
    """Lift an already-held cube to the taught right-warehouse height."""
    if not isinstance(preview, bool):
        raise ValueError('preview must be a boolean')
    payload = {'action': 'lift_saved', 'mode': 'preview' if preview else 'execute',
               'request_id': request_id or uuid.uuid4().hex}
    if not preview:
        payload['confirm_grasp'] = True
    return _post(base_url, '/api/grab', payload)


def status(base_url='http://127.0.0.1:8080'):
    return _read_status(base_url, '/api/grasp/status')


def wait_for_grasp(job_id, base_url='http://127.0.0.1:8080', timeout_s=120.):
    """Follow an accepted job locally. Never retry or start a motor action."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result = status(base_url)
        if result.get('job_id') != job_id:
            raise RuntimeError('Job is no longer current. Inspect /api/grasp/status before a new request.')
        if not result.get('busy'):
            return result
        time.sleep(.25)
    raise RuntimeError('Job is not yet confirmed complete. Check status before retrying.')


def teach_warehouse_center(request_id=None, base_url='http://127.0.0.1:8080'):
    """Save a reference with the chassis parked alongside the right marker center."""
    return _post(base_url, '/api/look-around/start',
                 {'direction': 'warehouse_teach', 'request_id': request_id or uuid.uuid4().hex})


def watch_warehouse(request_id=None, base_url='http://127.0.0.1:8080'):
    """Restore the taught view and align the chassis by driving forward or backward."""
    return _post(base_url, '/api/look-around/start',
                 {'direction': 'warehouse', 'request_id': request_id or uuid.uuid4().hex})


def watch_status(base_url='http://127.0.0.1:8080'):
    """Read the current camera or warehouse job, including its request_id and phase."""
    return _read_status(base_url, '/api/look-around/status')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', metavar='COLOR|lift|lift-saved|teach_warehouse_center|watch_warehouse|watch_status',
                        help='Cube color, lift an already-held cube, or a warehouse command')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--execute', action='store_true', help='Move the arm for an explicitly confirmed lift')
    parser.add_argument('--height-mm', type=float, help='Vertical rise from the current grip (default 50 mm)')
    parser.add_argument('--max-pitch-change-deg', type=float, help='Maximum gripper pitch change for a relative lift')
    parser.add_argument('--wait', action='store_true', help='Wait for an accepted grasp job and print its final status')
    parser.add_argument('--request-id')
    parser.add_argument('--base-url', default='http://127.0.0.1:8080')
    parser.add_argument('--no-reposition', action='store_true',
                        help='Keep the chassis still; use only the arm')
    parser.add_argument('--pick-and-lift', action='store_true',
                        help='In warehouse view, pick the closest cube and lift it to the saved height')
    args = parser.parse_args()
    if args.command != 'lift' and (args.height_mm is not None or args.max_pitch_change_deg is not None):
        parser.error('--height-mm and --max-pitch-change-deg apply only to a relative lift')
    if args.wait and (args.preview or args.command in ('teach_warehouse_center','watch_warehouse','watch_status')
                      or (args.command in ('lift','lift-saved') and not args.execute)):
        parser.error('--wait requires an executable grasp or lift')
    if args.command not in ('lift', 'lift-saved') and args.execute:
        parser.error('--execute applies only to lift and lift-saved')
    if args.pick_and_lift and args.command in ('lift', 'lift-saved', 'teach_warehouse_center', 'watch_warehouse', 'watch_status'):
        parser.error('--pick-and-lift requires a cube color')
    try:
        if args.command in ('lift', 'lift-saved'):
            if args.no_reposition:
                parser.error('--no-reposition applies only to color grabbing')
            try:
                options = dict(preview=not args.execute, request_id=args.request_id, base_url=args.base_url)
                if args.command == 'lift-saved':
                    result = lift_saved(**options)
                else:
                    result = lift_held(DEFAULT_LIFT_HEIGHT_MM if args.height_mm is None else args.height_mm,
                                       max_pitch_change_deg=args.max_pitch_change_deg, **options)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.command in ('teach_warehouse_center', 'watch_warehouse', 'watch_status'):
            if args.preview or args.no_reposition:
                parser.error('--preview and --no-reposition apply only to color grabbing')
            if args.command == 'watch_status':
                if args.request_id:
                    parser.error('watch_status reads the current camera or warehouse job')
                result = watch_status(args.base_url)
            elif args.command == 'teach_warehouse_center':
                result = teach_warehouse_center(request_id=args.request_id, base_url=args.base_url)
            else:
                result = watch_warehouse(request_id=args.request_id, base_url=args.base_url)
        else:
            result = grab(args.command, preview=args.preview, request_id=args.request_id,
                          allow_reposition=not args.no_reposition, auto_lift=args.pick_and_lift, base_url=args.base_url)
        result.pop('preview_jpeg', None)
        if args.wait:
            result['status'] = wait_for_grasp(result['job_id'], args.base_url)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.wait and result['status'].get('phase') in ('FAULT', 'STOPPED'):
            raise SystemExit(1)
    except GrabError as exc:
        print(json.dumps(exc.response, ensure_ascii=False, indent=2))
        raise SystemExit(1)
