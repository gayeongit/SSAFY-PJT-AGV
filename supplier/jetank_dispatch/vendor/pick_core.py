from pick_approach import eligible_cube
# Extracted definitions from pick.source.ipynb

def set_tilt(angle, speed=150):
    '''5번 서보(카메라 틸트). + 가 아래쪽. 레포 기준 한계 -40(위) ~ +65(아래)'''
    angle = max(-40, min(65, angle))
    _expected[5] = TTLServo.servoAngleCtrl(5, angle, 1, speed)
    time.sleep(SERVO_DELAY)
    return angle

def set_pan(angle, speed=150):
    '''1번 서보(팔+카메라 좌우). angle 은 "진짜 정면" 기준이고 보정값을 자동으로 더함. + 가 오른쪽'''
    command = CFG['calib']['pan_center'] + angle
    lim = CFG['calib'].get('pan_cmd_limit', 104)     # 서보 각도 제한(raw 20~1003, 약 ±104도) 안쪽
    if not -lim <= command <= lim:
        raise ValueError('팬 보정 후 명령이 제한 ±{}도를 벗어납니다'.format(lim))
    _expected[1] = TTLServo.servoAngleCtrl(1, command, 1, speed)
    time.sleep(SERVO_DELAY)

def set_drive_pose(pose=None, wait=1.5):
    p = pose or CFG['drive_pose']
    set_pan(p['pan'])
    a2, a3 = TTLServo.xyInput(p['arm_x'], p['arm_y'])[:2]
    _expected[2] = TTLServo.returnOffset(2, a2 + 90, 1)
    _expected[3] = TTLServo.returnOffset(3, a3, -1)
    time.sleep(SERVO_DELAY)
    set_tilt(p['tilt'])
    time.sleep(wait)

def wait_camera_pose(log_path=None, timeout=5.0, tol_deg=2.0):
    # 팔을 움직이지 않는 스캔에서는 이번에 명령한 팬/틸트만 도착 검사.
    deadline = time.monotonic() + timeout
    consecutive = 0
    last = {}
    output = open(log_path, 'a') if log_path else None
    try:
        writer = csv.writer(output) if output else None
        if writer and output.tell() == 0:
            writer.writerow(['time','servo','target_raw','actual_raw','error_deg','comm','device_error'])
        while time.monotonic() < deadline:
            if not _run['on']:
                raise RuntimeError('사용자 정지')
            good = True
            for sid in (1,5):
                if sid not in _expected:
                    raise RuntimeError('서보 목표값 없음: {}'.format(sid))
                value, comm, error = TTLServo.packetHandler.read4ByteTxRx(
                    TTLServo.portHandler, sid, TTLServo.ADDR_SCS_PRESENT_POSITION)
                raw = TTLServo.SCS_LOWORD(value)
                valid = comm == TTLServo.COMM_SUCCESS and error == 0 and 0 <= raw <= 1023
                delta = (raw-_expected[sid])*DEG_PER_UNIT if valid else None
                last[sid] = '{:+.1f}deg'.format(delta) if valid else '통신/위치 읽기 실패'
                good = good and valid and abs(delta) <= tol_deg
                if writer:
                    writer.writerow([time.time(),sid,_expected[sid],raw,delta,comm,error])
                time.sleep(SERVO_DELAY)
            if output:
                output.flush()
            consecutive = consecutive+1 if good else 0
            if consecutive >= 3:
                interruptible_wait(0.2)
                return
            interruptible_wait(0.1)
        raise RuntimeError('팬/틸트 도착 시간 초과: ' + str(last))
    finally:
        if output:
            output.close()

def color_mask(hsv, color):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in OBJECT_COLORS[color]:
        mask |= cv2.inRange(hsv, (lo, int(SCAN['sat_min']), int(SCAN['val_min'])), (hi, 255, 255))
    return mask

def pixel_ray(u, v, tilt):
    '''화면 픽셀 -> 로봇 기준 광선 (x 오른쪽, y 앞, z 위). 등거리 어안 + 틸트만큼 숙임'''
    W, H = CFG['camera']['width'], CFG['camera']['height']
    k = math.radians(SCAN['hfov_deg']) / W
    du, dv = u - W / 2.0, v - H / 2.0
    rr = math.hypot(du, dv) + 1e-6
    th = min(rr * k, math.radians(89.0))
    xn, yn = math.tan(th) * du / rr, math.tan(th) * dv / rr
    p = math.radians(SCAN['pitch0_deg'] + tilt)
    return xn, math.cos(p) - math.sin(p) * yn, -math.sin(p) - math.cos(p) * yn

def pixel_azimuth(u, v, tilt):
    '''그 픽셀이 팬 축 기준 좌우 몇 도인지 (+ 오른쪽)'''
    rx, ry, _ = pixel_ray(u, v, tilt)
    return math.degrees(math.atan2(rx, ry))

def ground_dist(u, v, tilt):
    '''그 픽셀이 바닥이라면 카메라 아래에서 수평 거리 mm (수평선 위면 None). 대략값'''
    rx, ry, rz = pixel_ray(u, v, tilt)
    if rz > -1e-3:
        return None
    t = SCAN['cam_h_mm'] / -rz
    return t * math.hypot(rx, ry)


# JETANK STEP 모델(Waveshare 제공)에서 읽은 실제 치수 (mm). 팬 축 기준, 바닥 기준

def reach_of(cx, bottom_y, tilt, pan=None):
    '''팬 축 기준 큐브 거리를 '잡을 팔 x' 단위로 (거리 보정 4번에서 맞춤)'''
    r = reach_raw(cx, bottom_y, tilt, pan)
    if r is None:
        return None
    k = None if pan is None else SCAN.get('reach_corr_L' if pan < 0 else 'reach_corr_R')
    k = k or SCAN.get('reach_corr')     # 거리별로 남는 오차 보정 (튜닝 노트북 4번에서 맞춤, 2차식, 좌우 따로)
    if k:
        u = max(-1.4, min(1.4, (r - 175.0) / 25.0))
        r -= k[0] + k[1] * u + k[2] * u * u
    return r

def cube_roi(H):
    return int(SCAN['cube_roi_top_pct'] / 100.0 * H), int(SCAN['cube_roi_bottom_pct'] / 100.0 * H)

def _solidity(labels, i, x, y, w, h, area):
    '''덩어리 면적 / 볼록 껍질 면적. 큐브는 어느 각도로 놓여도 볼록해서 높고, 찢어진 색종이·그림자는 낮음'''
    sub = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
    cnts = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not cnts:
        return 0.0
    hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
    return min(1.0, area / hull) if hull > 0 else 0.0

def find_cubes(frame, tilt):
    '''한 장에서 큐브 후보 목록. 각 후보: color, cx, cy, x, y, w, h, area, dist, ok, why'''
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    W = frame.shape[1]
    rpp = math.radians(SCAN['hfov_deg']) / W
    y0, y1 = cube_roi(frame.shape[0])
    out = []
    for color in OBJECT_COLORS:
        m = color_mask(hsv, color)
        m[:y0] = 0                       # ROI 밖 제거
        m[y1:] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            x, y, w, h, area = [int(a) for a in stats[i]]
            if area < SCAN['min_area']:
                continue
            cx, cy = float(cents[i][0]), float(cents[i][1])
            aspect = h / float(w)
            fill = area / float(w * h)
            dist = ground_dist(cx, y + h - 1, tilt)
            why = []
            if aspect < SCAN['min_aspect']:
                why.append('flat')           # 바닥 색종이는 비스듬히 보여서 납작함
            solid = _solidity(labels, i, x, y, w, h, area)
            # 비스듬히 놓인 큐브는 육각형으로 보여 상자 채움(fill)이 낮음 -> 볼록 정도(solidity)로 판단
            if solid < SCAN['min_solidity'] or fill < SCAN['min_fill_rot']:
                why.append('ragged')
            reach = None if dist is None else SCAN['cam_fwd_mm'] + dist + SCAN['cube_mm'] / 2.0
            # 거리 보정 뒤의 카메라 높이·각도는 실제 치수가 아니라 '팔 x 에 맞춘 값'이라 dist 로 크기를 따지면
            # 가까운 큐브가 '너무 크다'로 탈락함 -> 팬 축 기준 거리(reach)로 판단
            # 큐브 폭: 150mm 에서 cube_px_150 px (11/11 맵 위 실측 61px), 거리에 반비례
            if reach is None or not 40 <= reach <= SCAN['cube_reach_max']:
                why.append('far')
            else:
                exp_w = SCAN['cube_px_150'] * 150.0 / reach
                if not 0.5 * exp_w <= w <= 2.0 * exp_w:
                    why.append('size')
            if x <= 1 or x + w >= W - 1:
                why.append('edge')
            if 0 < y0 and y <= y0 + 1:
                why.append('roi')            # ROI 위 경계에 잘림
            out.append({'color': color, 'cx': cx, 'cy': cy, 'x': x, 'y': y, 'w': w, 'h': h,
                        'area': area, 'aspect': round(aspect, 2), 'fill': round(fill, 2), 'solid': round(solid, 2),
                        'dist': None if dist is None else round(dist), 'ok': not why,
                        'why': '+'.join(why)})
    return out

def draw_cubes(frame, cands, tag='', target=None):
    vis = frame.copy()
    W, H = vis.shape[1], vis.shape[0]
    cv2.line(vis, (W // 2, 0), (W // 2, H), (255, 255, 255), 1)
    ry0, ry1 = cube_roi(H)
    cv2.rectangle(vis, (0, ry0), (W - 1, min(H - 1, ry1)), (0, 165, 255), 1)   # 큐브 ROI (주황)
    for c in cands:
        col = DRAW_BGR[c['color']] if c['ok'] else (128, 128, 128)
        cv2.rectangle(vis, (c['x'], c['y']), (c['x'] + c['w'], c['y'] + c['h']), col, 2 if c['ok'] else 1)
        label = '{} {}'.format(c['color'][0], c['dist'] if c['ok'] else c['why'])
        cv2.putText(vis, label, (c['x'], max(10, c['y'] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    if target is not None:
        cv2.circle(vis, (int(target['cx']), int(target['cy'])), 4, (0, 255, 255), -1)
    cv2.putText(vis, tag, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return vis

def pan_limits():
    '''쓸 수 있는 팬 범위 (정면 기준 각도). 서보 명령 한계 ±pan_cmd_limit 와
    몸체에 닿는 각도(오른쪽 팬(냉각팬) 때문에 +90, calib.pan_max / pan_min) 중 좁은 쪽'''
    cal = CFG['calib']
    pc = cal['pan_center']
    lim = cal.get('pan_cmd_limit', 104)
    # 잡을 때 쓰는 범위: 왼쪽 -90 (서보 끝) ~ 오른쪽 +95 (냉각팬 전). 탐색 각도(scan left/right_deg)와 별개
    return max(-lim - pc, cal.get('pan_min', -90)), min(lim - pc, cal.get('pan_max', 95))

def move_camera(pan, tilt, log_path=None):
    lo, hi = pan_limits()
    pan = max(lo, min(hi, pan))
    set_pan(pan)
    set_tilt(tilt)
    interruptible_wait(0.25)
    wait_camera_pose(log_path)
    return pan

def _pick_track(cands, color, near_x):
    '''조준 중: 같은 색 후보 중 예상 위치(near_x)에 가장 가까운 것. 모양 통과한 것 우선'''
    same = [c for c in cands if c['color'] == color]
    if not same:
        return None
    pool = [c for c in same if eligible_cube(c,SCAN)]
    if not pool:
        return None
    best = min(pool, key=lambda c: abs(c['cx'] - near_x))
    return best if abs(best['cx'] - near_x) <= 80 else None

def aim_at(color, pan, cx, cy, tilt, folder, tag):
    '''팬을 돌려 큐브를 화면 가운데로. 결과 dict
    카메라가 팬 축보다 앞에 있어서(시차) 큐브가 가까울수록 팬 1도에 화면이 더 많이 움직임.
    -> 첫 이동은 렌즈 모델로, 그다음부터는 "실제로 팬 1도에 몇 px 움직였나"를 재서 보정(할선법)'''
    W = CFG['camera']['width']
    lo, hi = pan_limits()
    servo_log = os.path.join(folder, 'servo_positions.csv')
    hist = []
    last = None
    err = cx - W / 2.0
    az = pixel_azimuth(cx, cy, tilt)
    k_model = abs(err / az) if abs(az) > 0.5 else W / float(SCAN['hfov_deg'])   # px / 도
    k = k_model
    near_x = cx
    recover = 0
    for it in range(int(SCAN['aim_iters'])):
        gain = SCAN['aim_gain'] * (0.7 if it == 0 else 1.0)    # 첫 이동은 조심스럽게
        step = gain * err / k
        step = max(-SCAN['aim_max_step'], min(SCAN['aim_max_step'], step))
        prev_pan, prev_err = pan, err
        new_pan = move_camera(pan + step, tilt, servo_log)
        moved = new_pan - pan
        near_x = W / 2.0 + err - k * moved          # 예상 위치 (추적용)
        pan = new_pan
        found = []
        frame = None
        for _ in range(2):
            frame = fresh_frame()
            c = _pick_track(find_cubes(frame, tilt), color, near_x)
            if c:
                found.append(c)
        if not found:
            cv2.imwrite(os.path.join(folder, '{}_aim{}_lost.png'.format(tag, it)), frame)
            if recover < 2:                           # 너무 많이 돌아서 화면 밖 -> 되돌리고 더 작게
                recover += 1
                pan = move_camera(prev_pan, tilt, servo_log)
                err = prev_err
                k *= 2.0
                hist.append('lost')
                continue
            return {'result': 'lost', 'pan': round(pan, 1), 'iters': it + 1, 'hist': hist}
        c = sorted(found, key=lambda a: a['cx'])[len(found) // 2]
        last = c
        new_err = c['cx'] - W / 2.0
        if abs(moved) > 1.0:                          # 실제 px/도 측정 -> 다음 이동에 반영
            k_obs = (err - new_err) / moved
            if 0.3 * k_model <= k_obs <= 6.0 * k_model:
                k = 0.7 * k_obs + 0.3 * k
        err = new_err
        hist.append(round(err, 1))
        vis = draw_cubes(frame, find_cubes(frame, tilt), 'aim {} pan {:+.1f} err {:+.0f}px'.format(it, pan, err), c)
        image_w.value = bgr8_to_jpeg(vis)
        cv2.imwrite(os.path.join(folder, '{}_aim{}.png'.format(tag, it)), vis)
        tol = max(SCAN['aim_tol_px'], k * SCAN['aim_tol_deg'])   # 가까울수록 1도 = 더 많은 px
        if abs(err) > tol and err * prev_err < 0 and max(abs(err), abs(prev_err)) <= 3 * tol:
            # 좌우로 왔다 갔다 (서보 유격·큐브 테두리 흔들림) -> 두 점 사이 오차 0 이 되는 팬으로 한 번에
            tpan = prev_pan + (pan - prev_pan) * prev_err / (prev_err - err)
            pan = move_camera(tpan, tilt, servo_log)
            frame = fresh_frame()
            c2 = _pick_track(find_cubes(frame, tilt), color, W / 2.0)
            if c2:
                c = last = c2
                err = c['cx'] - W / 2.0
                hist.append('mid {}'.format(round(err, 1)))
                vis = draw_cubes(frame, find_cubes(frame, tilt), 'aim {}m pan {:+.1f} err {:+.0f}px'.format(it, pan, err), c)
                image_w.value = bgr8_to_jpeg(vis)
                cv2.imwrite(os.path.join(folder, '{}_aim{}m.png'.format(tag, it)), vis)
                if abs(err) <= 1.5 * tol:
                    err = 0.0                         # 집게 폭 안이면 조준 완료로
        if abs(err) <= tol:
            dist = ground_dist(c['cx'], c['y'] + c['h'] - 1, tilt)
            return {'result': 'aimed', 'pan': round(pan, 1), 'cx': round(c['cx'], 1),
                    'bottom_y': c['y'] + c['h'] - 1, 'dist_mm': None if dist is None else round(dist),
                    'w': c['w'], 'h': c['h'], 'iters': it + 1, 'hist': hist, 'px_per_deg': round(k, 2),
                    'tilt': tilt, 'reach_mm': (lambda r: None if r is None else round(r))(reach_of(c['cx'], c['y'] + c['h'] - 1, tilt, pan))}
        if (pan <= lo + 0.1 and err < 0) or (pan >= hi - 0.1 and err > 0):
            return {'result': 'pan_limit', 'pan': round(pan, 1), 'iters': it + 1, 'hist': hist}
    return {'result': 'not_centered', 'pan': round(pan, 1), 'cx': last and round(last['cx'], 1),
            'iters': int(SCAN['aim_iters']), 'hist': hist}

def read_raw(sid):
    value, comm, err = TTLServo.packetHandler.read4ByteTxRx(
        TTLServo.portHandler, sid, TTLServo.ADDR_SCS_PRESENT_POSITION)
    time.sleep(SERVO_DELAY)
    raw = TTLServo.SCS_LOWORD(value)
    return raw if comm == TTLServo.COMM_SUCCESS and err == 0 and 0 <= raw <= 1023 else None

def arm_safe(x, y):
    x = max(PICK['x_min'], min(PICK['x_max'], x))
    y = max(PICK['y_min'], min(PICK['y_max'], y))
    if x < PICK['x_near'] and y < PICK['y_low']:
        y = PICK['y_low']                 # 로봇 가까이에서는 낮게 못 내림 (몸체/카메라)
    return x, y

def arm_cmd(x, y):
    '''팔 끝을 (x, y) mm 로. 안전 범위로 자르고, 낮으면 틸트를 0 이상으로'''
    x, y = arm_safe(x, y)
    if y < PICK['y_low'] and (_expected.get(5) is None or
                              (_expected[5] - TTLServo.returnOffset(5, 0, 1)) < 0):
        set_tilt(0)
    a2, a3 = TTLServo.xyInput(x, y)[:2]
    _expected[2] = TTLServo.returnOffset(2, a2 + 90, 1)
    _expected[3] = TTLServo.returnOffset(3, a3, -1)
    time.sleep(SERVO_DELAY)
    ARM['x'], ARM['y'] = x, y
    return x, y

def grip_deg(raw):
    return (raw - TTLServo.returnOffset(4, 0, 1)) * 180.0 / 850

class Gripper(object):
    '''닫다가 서보 위치가 멈추면 정지. 멈춘 각도가 grip_empty_deg 보다 더 닫혔으면 빈손.
    state: open / closing / hold / empty'''
    def __init__(self):
        self.state, self.hist, self.hold_raw = 'open', [], None

    def _torque(self):
        '''그리퍼만 토크 제한을 grip_torque 로 (전원 껐다 켜면 256 으로 돌아가므로 매번 설정)'''
        try:
            TTLServo.packetHandler.write2ByteTxRx(TTLServo.portHandler, 4, 48, int(PICK['grip_torque']))
        except Exception:
            pass
        time.sleep(SERVO_DELAY)

    def open(self):
        self._torque()
        TTLServo.servoAngleCtrl(4, PICK['grip_open_deg'], 1, PICK['grip_speed'])
        time.sleep(SERVO_DELAY)
        self.state, self.hist, self.hold_raw = 'open', [], None

    def close(self):
        self._torque()
        TTLServo.servoAngleCtrl(4, PICK['grip_close_deg'], 1, PICK['grip_speed'])
        time.sleep(SERVO_DELAY)
        self.state, self.hist = 'closing', []

    def stop(self):
        TTLServo.servoStop(4)
        time.sleep(SERVO_DELAY)

    def relax(self):
        '''토크 끄기 (열이 안 나게). 큐브를 잡고 있을 땐 쓰지 말 것'''
        try:
            TTLServo.packetHandler.write1ByteTxRx(TTLServo.portHandler, 4, 40, 0)
        except Exception:
            pass
        time.sleep(SERVO_DELAY)

    def poll(self):
        '''closing 중일 때 주기적으로 호출. 상태가 바뀌면 그 상태 문자열 반환'''
        if self.state != 'closing':
            return None
        raw = read_raw(4)
        if raw is None:
            return None
        self.hist.append(raw)
        h = self.hist[-4:]
        if len(self.hist) >= 6 and max(h) - min(h) <= 4:      # 더 안 움직임
            if grip_deg(raw) <= PICK['grip_empty_deg']:
                self.stop()
                self.state = 'empty'          # 거의 끝까지 닫힘 = 못 잡음
                return 'empty'
            self.hold_raw = raw
            sq = max(PICK['grip_close_deg'], grip_deg(raw) - PICK.get('grip_squeeze_deg', 6))
            TTLServo.servoAngleCtrl(4, sq, 1, PICK['grip_speed'])   # 토크 끄지 말고 조금 더 조여서 쥐는 힘 유지
            time.sleep(SERVO_DELAY)
            self.state = 'hold'               # 중간에 멈춤 = 큐브 잡음
            return 'hold'
        return None

def _pan_off(M, R, pan=None):
    '''팬 보정: 카메라와 집게가 옆으로 떨어져 있으면 가까울수록 보정각이 큼 -> 1000/R 에 대한 직선
    왼쪽/오른쪽을 따로 맞춘 값(fit_pan_L / fit_pan_R, 튜닝 노트북)이 있으면 그쪽을 씀'''
    M = M or {}
    side = None if pan is None else ('fit_pan_L' if pan < 0 else 'fit_pan_R')
    a, b = M.get(side) or M.get('fit_pan', [0.0, 0.0])
    return a + b * 1000.0 / max(R, 50)

def reach_from_info(info):
    '''조준 결과에서 실제 거리 R (현재 거리 보정값으로 다시 계산)'''
    if info.get('cx') is not None and info.get('bottom_y') is not None:
        r = reach_of(info['cx'], info['bottom_y'], info.get('tilt', SCAN['tilt']), info.get('pan'))
        if r is not None:
            return r
    return info.get('reach_mm')

def grasp_target(info):
    '''잡는 팔 좌표와 팬 보정. 반환 (x, y, pan_off, R, 모델 출처)'''
    M = PICK.get('model') or {}
    src = '시연 {}개로 맞춘 값'.format(M.get('n_demos')) if 'c' in M else '기본값(시연 없음)'
    R = reach_from_info(info)
    if R is None:
        return None
    c = M.get('c', PICK['grasp_c_default'])
    y = M.get('y', PICK['grasp_y_default'])
    return R + c, y, _pan_off(M, R, info.get('pan')), R, src

def reachable(x, y):
    '''팔이 닿는 좌표인지. 너무 멀거나(x_max / 팔 길이), 몸체 가까이(x < x_near)에서 바닥까지 내려가야 하면 안 됨
    (arm_safe 가 x < x_near 이면 y 를 y_low 로 올려 버려서 허공을 잡게 됨)'''
    if x < PICK['x_near'] and y < PICK['y_low']:
        return False
    return x <= PICK['x_max'] and math.hypot(x, y) <= PICK['arm_r_max']

def _approach(gx, gy):
    up, back = PICK['approach_above'], PICK['approach_back']
    return [(PICK['x_near'] + 5, max(ARM['y'], PICK['home_y'])),
            (max(PICK['x_near'] + 5, gx - back), gy + up),
            (gx, gy + up),
            (gx, gy)]

def _vote(frames_cands):
    '''3장 중 2장 이상에서 같은 색이 비슷한 위치(40px 이내)에 나오면 확정. 색별 대표 후보'''
    out = []
    for color in OBJECT_COLORS:
        per = [max([c for c in cs if c['ok'] and c['color'] == color], key=lambda a: a['area'], default=None)
               for cs in frames_cands]
        per = [c for c in per if c]
        if len(per) < 2:
            continue
        xs = sorted(c['cx'] for c in per)
        mid = xs[len(xs) // 2]
        near = [c for c in per if abs(c['cx'] - mid) <= 40]
        if len(near) >= 2:
            near.sort(key=lambda a: a['area'])
            out.append(dict(near[len(near) // 2], votes=len(near)))
    return out

def _reaim(info):
    '''못 잡았을 때: 카메라를 큐브 쪽으로 다시 돌려 새로 조준 (건드려서 밀리거나 돌았을 수 있음)'''
    tilt = float(SCAN['tilt'])
    folder = os.path.join(DEMO_DIR, 'scan')
    os.makedirs(folder, exist_ok=True)
    pan = move_camera(float(info['pan']), tilt)
    time.sleep(0.3)
    frame = fresh_frame()
    cands = [c for c in find_cubes(frame, tilt) if c['color'] == info.get('color') and eligible_cube(c,SCAN)]
    if not cands:
        return False
    c = min(cands, key=lambda a: abs(a['cx'] - frame.shape[1] / 2.0))
    aim = aim_at(c['color'], pan, c['cx'], c['cy'], tilt, folder, 'reaim')
    if aim.get('result') != 'aimed':
        return False
    info.update(aim)
    return True

def _reach_fit(cx, bottom_y, tilt):
    '''예전 방식: 카메라 높이·각도·팬 축 거리를 숫자로 맞춘 모델'''
    d = ground_dist(cx, bottom_y, tilt)
    return None if d is None else SCAN['cam_fwd_mm'] + d + SCAN['cube_mm'] / 2.0

def _reach_cad(cx, bottom_y, tilt, pan, m):
    '''CAD 방식: 카메라 위치는 STEP 모델 치수로 틸트에 따라 계산, 보정으로는 숙임 오프셋(delta)·화각(hfov)·
    차체 기울기(bx, by: 팬 방향마다 숙임이 조금씩 다른 것)·팔 기준점(c)만 맞춤. 틸트를 바꿔도 그대로 맞음'''
    t = math.radians(tilt + m['delta'])
    fwd = CAD_GEOM['tilt_fwd'] + CAD_GEOM['lens_r'] * math.cos(t)
    h = CAD_GEOM['tilt_h'] - CAD_GEOM['lens_r'] * math.sin(t)
    pr = math.radians(pan or 0.0)
    pitch = tilt + m['delta'] + (0.0 if pan is None else m.get('bx', 0.0) * math.cos(pr) + m.get('by', 0.0) * math.sin(pr))
    W, H = CFG['camera']['width'], CFG['camera']['height']
    k = math.radians(m['hfov']) / W
    du, dv = cx - W / 2.0, bottom_y - H / 2.0
    rr = math.hypot(du, dv) + 1e-6
    th = min(rr * k, math.radians(89.0))
    xn, yn = math.tan(th) * du / rr, math.tan(th) * dv / rr
    p = math.radians(pitch)
    rx, ry, rz = xn, math.cos(p) - math.sin(p) * yn, -math.sin(p) - math.cos(p) * yn
    if rz > -1e-3:
        return None
    return fwd + h / -rz * math.hypot(rx, ry) + CAD_GEOM['cube_half'] - m['c']

def reach_raw(cx, bottom_y, tilt, pan=None, mode=None):
    '''거리별 보정 전 값. geom_mode: 'cad'(STEP 치수) / 'fit'(예전)'''
    mode = mode or SCAN.get('geom_mode', 'fit')
    m = SCAN.get('cad_model')
    if mode == 'cad' and m:
        return _reach_cad(cx, bottom_y, tilt, pan, m)
    return _reach_fit(cx, bottom_y, tilt)

CAD_GEOM = {'tilt_fwd': 42.1,    # 팬 축 -> 틸트 축 (앞으로)
            'tilt_h': 120.2,     # 바닥 -> 틸트 축 높이
            'lens_r': 38.8,      # 틸트 축 -> 카메라 렌즈
            'cube_half': 15.0}   # 큐브 3cm: 앞면 -> 중심
