# -*- coding: utf-8 -*-
"""가상 세계: 맵 바닥 + 블록 + 로봇(바퀴·팬/틸트·팔·집게) + 카메라 렌더링.
실제 젯봇 코드는 jetbot / SCSCtrl 가짜 모듈을 통해 이 세계를 움직이고 본다.
좌표: 세계 mm, x 오른쪽(맵 이미지 가로), y 위쪽(맵 이미지 세로 반대), 각도 rad CCW."""
import json
import math
import os
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)

# JETANK CAD 치수 (vendor/pick_core.py CAD_GEOM, config/pick.json cad_model 과 같게)
TILT_FWD, TILT_H, LENS_R = 42.1, 120.2, 38.8
CAD_DELTA, CAD_HFOV = -11.16, 83.7
W, H = 320, 240


def raw_of(angle_deg, direction=1):
    return 512 + int(850.0 / 180.0 * angle_deg * direction)


def deg_of(raw, direction=1):
    return (raw - 512) * 180.0 / 850.0 * direction


class Servo:
    def __init__(self, raw, rate):
        self.raw = float(raw); self.goal = float(raw); self.rate = rate; self.torque = 1
        self.block = None          # 집게: 블록이 끼면 이 값에서 멈춤

    def step(self, dt):
        if not self.torque:
            return
        goal = self.goal
        if self.block is not None and goal < self.block:
            goal = self.block
        d = goal - self.raw
        m = self.rate * dt
        self.raw = goal if abs(d) <= m else self.raw + math.copysign(m, d)


class World:
    def __init__(self, config_path=None):
        self.cfg = json.load(open(config_path or os.path.join(SIM, 'world.json'), encoding='utf-8'))
        self.lock = threading.RLock()
        self.mm_per_px = float(self.cfg['map_mm_per_px'])
        self._load_map()
        self.left = self.right = 0.0
        self.x = self.y = self.th = 0.0
        self.servos = {1: Servo(raw_of(self.cfg['pan_center']), 700), 2: Servo(512, 900), 3: Servo(512, 900),
                       4: Servo(raw_of(-10), 260), 5: Servo(raw_of(25), 700)}
        self.arm_from = [100.0, 0.0]       # 팔 끝 (팬 축 기준 수평 x, 높이 y)
        self.arm_to = [100.0, 0.0]
        self.arm_goal_raw = (512, 512)
        self.cubes = []
        self.carried = None
        self.events = []
        self.trail = []
        self.fail_grips = 0             # 다음 집기 N회는 블록이 미끄러져 빈손
        self.frame = np.zeros((H, W, 3), np.uint8)
        self.frame_time = 0.0
        self.observers = []
        self._ray_cache = {}
        self.inventory = {}
        self.cube_mode = self.cfg.get('cube_mode', 'basic')
        self.place_robot(self.cfg['start']['station'], self.cfg['start']['direction'])
        self.running = True
        threading.Thread(target=self._physics, daemon=True).start()
        threading.Thread(target=self._camera, daemon=True).start()

    # ---------------- 맵 ----------------
    def _load_map(self):
        path = os.path.join(SIM, self.cfg['map_file'])
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError('맵 이미지를 읽지 못했습니다: ' + path)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # 인쇄 색이 아니라 실물 카메라에서 잰 칸 색(config/road.json median)으로 다시 칠한다
        recolor = self.cfg.get('station_bgr', {})
        for name, rule in self.cfg['station_hue'].items():
            lo, hi = rule
            if lo <= hi:
                m = (hsv[:, :, 0] >= lo) & (hsv[:, :, 0] <= hi)
            else:
                m = (hsv[:, :, 0] >= lo) | (hsv[:, :, 0] <= hi)
            m &= (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 80)
            if name in recolor:
                img[m] = recolor[name]
        dark = hsv[:, :, 2] < 90
        img[dark] = self.cfg.get('line_bgr', [40, 38, 38])
        paper = (~dark) & (hsv[:, :, 1] < 40)
        img[paper] = self.cfg.get('paper_bgr', [222, 226, 228])
        # 놓기 칸 위치 조정 (+ 는 주행선에서 멀어짐, - 는 가까워짐)
        x0, y0, x1, y1 = self.cfg['drop_square_px']
        b = int(self.cfg.get('drop_square_border_px', 24))
        if self.cfg.get('drop_square_inner_mm'):
            # 12/02: 실물은 일반 칸(15x15cm) 외곽선 '바깥쪽'에 검정 테이프를 붙여 만듦 -> 안쪽 = 15cm.
            # 그림의 칸을 지우고, 주행선 쪽 바깥 변 위치와 가로 중심은 그대로 둔 채 실물 크기로 다시 그림.
            paper = self.cfg.get('paper_bgr', [222, 226, 228])
            img[y0:y1, x0:x1] = paper
            inner = int(round(float(self.cfg['drop_square_inner_mm']) / self.mm_per_px))
            b = int(round(float(self.cfg.get('drop_square_tape_mm', 12)) / self.mm_per_px))
            outer = inner + 2 * b
            cx = (x0 + x1) // 2
            x0, x1, y0 = cx - outer // 2, cx - outer // 2 + outer, y1 - outer
            img[y0:y1, x0:x1] = self.cfg.get('line_bgr', [40, 38, 38])
            img[y0 + b:y1 - b, x0 + b:x1 - b] = paper
        shift = int(round(float(self.cfg.get('drop_square_shift_mm', 0)) / self.mm_per_px))
        sx = int(round(float(self.cfg.get('drop_square_shift_x_mm', 0)) / self.mm_per_px))
        if shift or sx:
            patch = img[y0:y1, x0:x1].copy()
            img[y0:y1, x0:x1] = self.cfg.get('paper_bgr', [222, 226, 228])
            img[y0 - shift:y1 - shift, x0 + sx:x1 + sx] = patch
        # 맵 종이 밖 바닥(카펫)을 둘러서 칸 옆 블록이 종이 밖에 있어도 보이게
        pad = int(float(self.cfg.get('floor_margin_mm', 250)) / self.mm_per_px)
        self.pad = pad
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        self.carpet = np.zeros(img.shape[:2], np.uint8)
        self.carpet[:pad, :] = 255; self.carpet[-pad:, :] = 255; self.carpet[:, :pad] = 255; self.carpet[:, -pad:] = 255
        img[self.carpet > 0] = (120, 121, 123)
        self.drop_px = [x0 + sx + b + pad, y0 - shift + b + pad, x1 + sx - b + pad, y1 - shift - b + pad]
        self.map_img = img
        self.map_h, self.map_w = img.shape[:2]
        self.stations = {}
        for name in self.cfg['station_hue']:
            col = np.array(recolor.get(name, [0, 0, 0]), np.uint8)
            m = np.all(img == col, axis=2).astype(np.uint8)
            n, lab, st, cent = cv2.connectedComponentsWithStats(m)
            if n > 1:
                big = [i for i in range(1, n) if st[i, 4] > 2000]
                if big:
                    xs = [cent[i][0] for i in big]; ys = [cent[i][1] for i in big]
                    self.stations[name] = self.px_to_mm(float(np.mean(xs)), float(np.mean(ys)))
        cx, cy = self.cfg['loop_center_px']
        self.loop_center = self.px_to_mm(cx + self.pad, cy + self.pad)

    def px_to_mm(self, u, v):
        return u * self.mm_per_px, (self.map_h - v) * self.mm_per_px

    def mm_to_px(self, x, y):
        return x / self.mm_per_px, self.map_h - y / self.mm_per_px

    # ---------------- 배치 ----------------
    def _line_point_near(self, x, y, radius=120.0):
        """칸 중심 근처에서 가장 가까운 주행선 픽셀(mm)."""
        u, v = self.mm_to_px(x, y)
        r = int(radius / self.mm_per_px)
        u0, v0 = int(max(0, u - r)), int(max(0, v - r))
        sub = self.map_img[v0:int(v + r), u0:int(u + r)]
        line = np.all(sub == np.array(self.cfg.get('line_bgr', [40, 38, 38]), np.uint8), axis=2)
        ys, xs = np.nonzero(line)
        if not len(xs):
            return x, y
        d = (xs + u0 - u) ** 2 + (ys + v0 - v) ** 2
        k = int(np.argmin(d))
        return self.px_to_mm(xs[k] + u0, ys[k] + v0)

    def _line_heading(self, x, y):
        """그 점에서 주행선 방향(접선) 추정."""
        u, v = self.mm_to_px(x, y)
        r = int(40 / self.mm_per_px)
        sub = self.map_img[int(v - r):int(v + r), int(u - r):int(u + r)]
        line = np.all(sub == np.array(self.cfg.get('line_bgr', [40, 38, 38]), np.uint8), axis=2)
        ys, xs = np.nonzero(line)
        if len(xs) < 5:
            return 0.0
        pts = np.stack([xs - xs.mean(), -(ys - ys.mean())], 1).astype(np.float32)
        _, _, vt = np.linalg.svd(pts, full_matrices=False)
        return math.atan2(vt[0][1], vt[0][0])

    def station_frame(self, station):
        """칸 근처 주행선 위 점, 선 방향(시계 방향 진행), 바깥쪽 단위벡터."""
        sx, sy = self.stations[station]
        x, y = self._line_point_near(sx, sy)
        fixed = (self.cfg.get('station_heading_deg') or {}).get(station)   # 노랑: 갈림길 두 선이 칸 위에서 엇갈려 자동으로 재면 어긋남
        th = self._line_heading(x, y) if fixed is None else math.radians(float(fixed))
        cx, cy = self.loop_center
        if (x - cx) * math.sin(th) - (y - cy) * math.cos(th) > 0:   # 반시계로 도는 방향이면 뒤집어 시계 방향으로
            th += math.pi
        ox, oy = x - cx, y - cy
        n = math.hypot(ox, oy) or 1.0
        return x, y, th, (ox / n, oy / n)

    def place_robot(self, station, direction, pose='start'):
        """pose='start': 사람이 출발 칸에 올려 둔 자세 (선 위, 칸을 지나가기 전: world.json start_back_mm 만큼 칸 중심 뒤).
        pose='arrival': 주행으로 그 칸에 도착해 선 자세 (world.json arrival_poses, 없으면 칸 중심 7cm 앞)."""
        with self.lock:
            x, y, th, _ = self.station_frame(station)
            if direction != 'clockwise':
                th += math.pi
            st = {'back_mm': float(self.cfg.get('start_back_mm', 0))} if pose == 'start' else {}
            if pose == 'arrival':
                st = (self.cfg.get('arrival_poses', {}).get(station, {}).get(direction)
                      or self.cfg.get('arrival_default', {'back_mm': 70}))
            back = float(st.get('back_mm', 0))
            side = float(st.get('right_mm', 0))      # + 는 진행 방향 오른쪽
            x, y = x - back * math.cos(th), y - back * math.sin(th)
            self.x, self.y = x + side * math.sin(th), y - side * math.cos(th)
            self.th = th + math.radians(float(st.get('yaw_deg', 0)))   # + 는 왼쪽으로 틀어짐
            self.left = self.right = 0.0
            self.trail = []
            self.events.append((time.time(), '로봇을 {} 칸에 놓음 ({}, {})'.format(
                station, '시계' if direction == 'clockwise' else '반시계', '도착 자세' if pose == 'arrival' else '출발 자세')))

    def relative_pose(self, station, direction):
        """지금 로봇 자세를 칸 기준(뒤로/오른쪽 mm, 왼쪽 각도)으로. 도착 자세 측정용."""
        x0, y0, th, _ = self.station_frame(station)
        if direction != 'clockwise':
            th += math.pi
        with self.lock:
            dx, dy, h = self.x - x0, self.y - y0, self.th
        back = -(dx * math.cos(th) + dy * math.sin(th))
        right = dx * math.sin(th) - dy * math.cos(th)
        yaw = (math.degrees(h - th) + 180) % 360 - 180
        return dict(back_mm=round(back), right_mm=round(right), yaw_deg=round(yaw))

    def pose(self):
        with self.lock:
            return self.x, self.y, self.th

    def set_pose(self, pose):
        with self.lock:
            self.x, self.y, self.th = pose
            self.left = self.right = 0.0
            self.trail = []

    # ---------------- 블록 ----------------
    def place_cubes(self, inventory=None, mode=None, seed=None, direction=None):
        """젯봇 칸별 재고({칸: {색: 개수}})만큼 칸 옆에 블록을 무작위로 놓는다.
        mode: basic(잡히는 범위) / hard(일부 어려운 위치) / unreachable(1개는 팔이 안 닿는 곳)"""
        import random
        with self.lock:
            if inventory is not None:
                self.inventory = inventory
            if mode:
                self.cube_mode = mode
            if direction:
                self.direction = direction
            inv = getattr(self, 'inventory', {}) or {}
            mode = getattr(self, 'cube_mode', self.cfg.get('cube_mode', 'basic'))
            self.cube_seed = int(seed if seed is not None else (self.cfg.get('cube_seed') or random.randrange(1, 10000)))
            rnd = random.Random(self.cube_seed)
            ranges = self.cfg['cube_ranges']
            keep = [c for c in self.cubes if c['state'] == 'held' or (c['state'] == 'floor' and self.in_drop_zone(c['x'], c['y']))]
            items = [(st, color) for st, colors in sorted(inv.items()) for color in ('red', 'blue', 'green') for _ in range(int(colors.get(color, 0)))]
            kinds = ['basic'] * len(items)
            if items and mode == 'hard':
                for i in rnd.sample(range(len(items)), max(1, len(items) // 2)):
                    kinds[i] = 'hard'
            if items and mode == 'unreachable':
                kinds[rnd.randrange(len(items))] = 'unreachable'
            new, per_station = [], {}
            d_ = getattr(self, 'direction', 'clockwise')
            stops = self.cfg.get('stop_poses', {}).get(d_, {})
            fwd_axis = float(self.cfg['robot']['pan_axis_fwd_mm'])
            for (st, color), kind in zip(items, kinds):
                if st not in self.stations:
                    continue
                r = ranges[kind]
                # 실물처럼 칸 기준으로 놓는다: 칸 바깥 흰 바닥(칸 옆), 진행 방향 쪽.
                # along = 칸 중심에서 진행 방향으로(mm), side = 주행선 중심에서 루프 바깥쪽으로(mm, 칸 끝 = 75)
                x0, y0, th, radial = self.station_frame(st)
                if d_ != 'clockwise':
                    th += math.pi
                px_, py_ = -math.sin(th), math.cos(th)
                if px_ * radial[0] + py_ * radial[1] < 0:
                    px_, py_ = -px_, -py_
                # 집으러 멈추는 자세의 팬 축 (basic 은 여기서 팔이 바로 닿는 곳만)
                sp = stops.get(st, {'back_mm': 70})
                back, right_ = float(sp.get('back_mm', 0)), float(sp.get('right_mm', 0))
                h = th + math.radians(float(sp.get('yaw_deg', 0)))
                ax_ = x0 - back * math.cos(th) + right_ * math.sin(th) + fwd_axis * math.cos(h)
                ay_ = y0 - back * math.sin(th) - right_ * math.cos(th) + fwd_axis * math.sin(h)
                bands = r['side_mm'] if isinstance(r['side_mm'][0], list) else [r['side_mm']]
                others = [c for c in new if c['station'] == st]
                k = len(others); n_here = sum(1 for s2, _ in items if s2 == st)
                lo, hi = r['along_mm']
                if n_here > 1:   # 같은 칸 여러 개: 진행 방향으로 칸을 나눠 한 구간씩
                    lo, hi = lo + (hi - lo) * k / n_here, lo + (hi - lo) * (k + 1) / n_here
                best = None
                for i_ in range(800):
                    along = rnd.uniform(lo, hi)
                    # 400번 안에 잡을 수 있는 곳이 없으면(코너 뒤 칸) 칸 끝에 조금 걸치는 곳까지 넓힌다
                    use = bands if i_ < 400 or (best and best[0][1]) or 'fallback_side_mm' not in r else [r['fallback_side_mm']]
                    side = rnd.uniform(*rnd.choice(use))
                    cx_ = x0 + along * math.cos(th) + side * px_
                    cy_ = y0 + along * math.sin(th) + side * py_
                    gap = min([math.hypot(cx_ - o['x'], cy_ - o['y']) for o in others] or [999])
                    ok_gap = gap >= float(self.cfg.get('cube_spacing_mm', 60))
                    ok_direct = ok_appr = True; lat_ = 0.0
                    if 'reach_mm' in r:
                        vx, vy = cx_ - ax_, cy_ - ay_
                        reach = math.hypot(vx, vy)
                        bearing = math.degrees(math.atan2(vx * px_ + vy * py_, vx * math.cos(h) + vy * math.sin(h)))
                        fwd_, lat_ = reach * math.cos(math.radians(bearing)), reach * math.sin(math.radians(bearing))
                        # 바로 닿는 곳을 먼저 찾고, 없으면(코너 뒤 칸) 집기 코드가 전후진으로 다가가 닿는 곳
                        ok_direct = r['reach_mm'][0] <= reach <= r['reach_mm'][1] and r['bearing_deg'][0] <= bearing <= r['bearing_deg'][1]
                        ok_appr = ok_direct or (r['reach_mm'][1] < reach <= r.get('approach_reach_max', 0)
                                                and lat_ < r.get('approach_lat_max', 0) and fwd_ > 30
                                                and r['bearing_deg'][0] - 25 <= bearing <= r['bearing_deg'][1])
                    score = (ok_gap, ok_appr, ok_direct, -lat_)   # 블록끼리 겹치지 않는 게 먼저, 다음은 잡히는 곳, 없으면 옆 거리가 가장 짧은 곳
                    if best is None or score > best[0]:
                        best = (score, cx_, cy_)
                    if ok_gap and ok_direct:
                        break
                best = best[1:]
                yaw = math.radians(rnd.uniform(*r['yaw_deg']) * rnd.choice((-1, 1)))
                new.append(dict(color=color, x=best[0], y=best[1], yaw=th + yaw, station=st, state='floor', kind=kind))
            self.cubes = keep + new
            if self.carried is not None and self.carried not in self.cubes:
                self.carried = None
            names = {'basic': '기본', 'hard': '어려운 위치 섞기', 'unreachable': '못 잡는 위치 포함'}
            self.events.append((time.time(), '블록 {}개 배치 · {} · 번호 {}'.format(len(new), names.get(mode, mode), self.cube_seed)))

    def reset_cubes(self):
        self.place_cubes()

    # ---------------- 물리 ----------------
    def gripper_deg(self):
        return deg_of(self.servos[4].raw)

    def pan_deg(self):
        return deg_of(self.servos[1].raw) - self.cfg['pan_center']

    def tilt_deg(self):
        return deg_of(self.servos[5].raw)

    def pan_axis(self):
        f = float(self.cfg['robot']['pan_axis_fwd_mm'])
        return self.x + f * math.cos(self.th), self.y + f * math.sin(self.th)

    def tip(self):
        px, py = self.pan_axis()
        phi = self.th - math.radians(self.pan_deg())
        ax, ay = self.arm_now()
        reach = ax + float(self.cfg['robot'].get('tip_extra_mm', 10))
        return px + reach * math.cos(phi), py + reach * math.sin(phi), ay

    def arm_now(self):
        # 2·3번 서보가 목표에 얼마나 갔는지로 팔 끝을 보간
        frac = 1.0
        for sid, goal in zip((2, 3), self.arm_goal_raw):
            s = self.servos[sid]
            span = abs(goal - s.start) if hasattr(s, 'start') else 0
            if span > 1:
                frac = min(frac, 1 - abs(goal - s.raw) / span)
        frac = max(0.0, min(1.0, frac))
        return [a + (b - a) * frac for a, b in zip(self.arm_from, self.arm_to)]

    def arm_command(self, x, y, raw2, raw3):
        with self.lock:
            self.arm_from = self.arm_now()
            self.arm_to = [float(x), float(y)]
            for sid, raw in ((2, raw2), (3, raw3)):
                self.servos[sid].start = self.servos[sid].raw
                self.servos[sid].goal = float(raw)
            self.arm_goal_raw = (raw2, raw3)

    def _physics(self):
        last = time.monotonic()
        k = float(self.cfg['robot']['mm_per_s_at_1'])
        b = float(self.cfg['robot']['track_mm'])
        # 12/22: 궤도 마찰. 달리면서 steer_dead 보다 조금 꺾으면 안 돌고 직진, 제자리에서 spin_dead 보다 약하면 안 돎
        dead = 2.0 * float(self.cfg['robot'].get('steer_dead', 0.0)) * k
        spin = 2.0 * float(self.cfg['robot'].get('spin_dead', 0.0)) * k
        while self.running:
            time.sleep(0.01)
            now = time.monotonic(); dt = now - last; last = now
            with self.lock:
                vl, vr = self.left * k, self.right * k
                v = (vl + vr) / 2.0; diff = vr - vl
                diff = math.copysign(max(0.0, abs(diff) - (dead if abs(v) > 1.0 else spin)), diff)
                w = diff / b
                self.th += w * dt
                self.x += v * math.cos(self.th) * dt
                self.y += v * math.sin(self.th) * dt
                if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 8:
                    self.trail.append((self.x, self.y))
                    del self.trail[:-1500]
                for s in self.servos.values():
                    s.step(dt)
                if len(self.events) > 400:
                    del self.events[:-200]
                if self.carried is not None:
                    tx, ty, _ = self.tip()
                    self.carried['x'], self.carried['y'] = tx, ty

    # 집게 이벤트 (가짜 TTLServo 에서 호출)
    def gripper_goal(self, raw):
        with self.lock:
            g = self.servos[4]
            closing = raw < g.raw - 3
            opening = raw > g.raw + 3
            g.goal = float(raw)
            if closing and self.carried is None:
                tx, ty, tz = self.tip()
                best = None
                for c in self.cubes:
                    if c['state'] != 'floor':
                        continue
                    d = math.hypot(c['x'] - tx, c['y'] - ty)
                    if d <= self.cfg['robot']['grip_tol_mm'] and tz <= self.cfg['robot']['grip_max_y']:
                        if best is None or d < best[0]:
                            best = (d, c)
                if best and self.fail_grips > 0:
                    self.fail_grips -= 1
                    g.block = None
                    self.events.append((time.time(), '집게: 일부러 실패시킴 (블록이 미끄러짐, 남은 실패 {}회)'.format(self.fail_grips)))
                elif best:
                    g.block = float(self.cfg['robot']['hold_raw'])
                    best[1]['state'] = 'held'
                    self.carried = best[1]
                    self.events.append((time.time(), '집게: {} 블록 잡음 (오차 {:.0f}mm)'.format(best[1]['color'], best[0])))
                else:
                    g.block = None
                    self.events.append((time.time(), '집게: 빈손 (팔 끝 근처에 블록 없음)'))
            elif opening:
                g.block = None
                if self.carried is not None:
                    c = self.carried; self.carried = None
                    c['state'] = 'floor'
                    c['x'], c['y'] = self.tip()[:2]
                    zone = self.in_drop_zone(c['x'], c['y'])
                    self.events.append((time.time(), '집게: {} 블록 내려놓음{}'.format(c['color'], ' (놓기 칸 안)' if zone else ' (놓기 칸 밖)')))

    def remove_cube(self, index):
        with self.lock:
            c = self.cubes.pop(index)
            if c is self.carried:
                self.carried = None
                self.servos[4].block = None
            self.events.append((time.time(), '{} 블록 치움'.format(c['color'])))

    def take_carried(self):
        # 12/10: 사람이 집게에 든 블록을 손으로 빼서 치움 (젯봇 화면 '물건 내려놓음 · 운반 상태 정리' 전에)
        with self.lock:
            c = self.carried
            if c is None:
                raise ValueError('집게에 든 블록이 없습니다')
            self.cubes.remove(c)
            self.carried = None
            self.servos[4].block = None
            self.events.append((time.time(), '사람이 집게에서 {} 블록 빼냄'.format(c['color'])))

    def status(self):
        with self.lock:
            g = self.servos[4]
            return dict(
                x=round(self.x), y=round(self.y), heading=round(math.degrees(self.th)) % 360,
                left=round(self.left, 2), right=round(self.right, 2),
                pan=round(self.pan_deg(), 1), tilt=round(self.tilt_deg(), 1),
                arm=[round(v) for v in self.arm_now()],
                gripper=round(deg_of(g.raw), 1), carrying=self.carried['color'] if self.carried else None,
                cubes=[dict(color=c['color'], state=c['state'], x=round(c['x']), y=round(c['y']), station=c.get('station'),
                            kind=c.get('kind', 'basic'), in_drop=self.in_drop_zone(c['x'], c['y'])) for c in self.cubes],
                cube_mode=getattr(self, 'cube_mode', self.cfg.get('cube_mode', 'basic')), cube_seed=getattr(self, 'cube_seed', None), fail_grips=self.fail_grips, 
                stations=sorted(self.stations),
                events=[dict(t=time.strftime('%H:%M:%S', time.localtime(t)), msg=m) for t, m in self.events[-40:]])

    def in_drop_zone(self, x, y):
        z = self.drop_px
        u, v = self.mm_to_px(x, y)
        return bool(z[0] <= u <= z[2] and z[1] <= v <= z[3])

    def clear_drop_zone(self):
        with self.lock:
            before = len(self.cubes)
            self.cubes = [c for c in self.cubes if not (c['state'] == 'floor' and self.in_drop_zone(c['x'], c['y']))]
            n = before - len(self.cubes)
            if n:
                self.events.append((time.time(), '놓기 칸 블록 {}개 치움 (쌓기 측이 가져감)'.format(n)))
            return n

    # ---------------- 카메라 ----------------
    def _view(self, tilt):
        """12/22: 주행 자세(숙임 25도)는 실물 주행 사진으로 맞춘 화각·숙임(world.json drive_camera),
        더 숙인 탐색·조준·놓기 자세는 집기 코드의 CAD 값(팔로 재서 맞춘 거리)을 그대로 쓴다. 반환 (화각, 쓸 숙임)"""
        d = self.cfg.get('drive_camera') or {}
        if d and tilt <= float(d.get('max_tilt_deg', 32)):
            return float(d['hfov_deg']), tilt + float(d.get('tilt_add_deg', 0))
        return CAD_HFOV, tilt

    def _rays(self, tilt, hfov=CAD_HFOV):
        key = (round(tilt, 1), hfov)
        if key not in self._ray_cache:
            k = math.radians(hfov) / W
            u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
            du, dv = u - W / 2.0, v - H / 2.0
            rr = np.hypot(du, dv) + 1e-6
            th = np.minimum(rr * k, math.radians(89))
            xn, yn = np.tan(th) * du / rr, np.tan(th) * dv / rr
            p = math.radians(tilt + CAD_DELTA)
            self._ray_cache[key] = (xn, math.cos(p) - math.sin(p) * yn, -math.sin(p) - math.cos(p) * yn)
            if len(self._ray_cache) > 200:
                self._ray_cache.pop(next(iter(self._ray_cache)))
        return self._ray_cache[key]

    def render(self):
        with self.lock:
            pan, tilt = self.pan_deg(), self.tilt_deg()
            ax, ay = self.pan_axis(); th = self.th
            cubes = [dict(c) for c in self.cubes if c['state'] == 'floor']
        hfov, tilt = self._view(tilt)
        rx, ry, rz = self._rays(tilt, hfov)
        t = math.radians(tilt + CAD_DELTA)
        fwd = TILT_FWD + LENS_R * math.cos(t); hz = TILT_H - LENS_R * math.sin(t)
        phi = th - math.radians(pan)
        f = (math.cos(phi), math.sin(phi)); r = (math.sin(phi), -math.cos(phi))
        lx, ly = ax + fwd * f[0], ay + fwd * f[1]
        dx = rx * r[0] + ry * f[0]; dy = rx * r[1] + ry * f[1]; dz = rz
        down = dz < -1e-4
        tg = np.where(down, hz / np.where(down, -dz, 1), np.inf)
        gx, gy = lx + tg * dx, ly + tg * dy
        gx = np.where(down, gx, 0.0); gy = np.where(down, gy, 0.0)
        u = (gx / self.mm_per_px).astype(np.float32)
        v = (self.map_h - gy / self.mm_per_px).astype(np.float32)
        img = cv2.remap(self.map_img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        outside = (u < 0) | (v < 0) | (u >= self.map_w - 1) | (v >= self.map_h - 1)
        outside |= cv2.remap(self.carpet, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255) > 0
        # 카펫 (맵 밖 바닥)
        noise = ((np.sin(gx * 0.013) + np.cos(gy * 0.011) + 0.5 * np.sin((gx + gy) * 0.05)) * 5).astype(np.int16)
        carpet = np.clip(np.stack([118 + noise, 120 + noise, 122 + noise], -1), 0, 255).astype(np.uint8)
        img[outside] = carpet[outside]
        # 벽 (수평선 위)
        wall = np.zeros_like(img); wall[:] = (150, 150, 148)
        sky = ~down | (tg > 4000)
        img[sky] = wall[sky]
        # 블록 (상자) - 광선/상자 교차
        depth = np.where(down, tg, np.inf)
        half = 20.0
        for c in cubes:
            cs, sn = math.cos(-c['yaw']), math.sin(-c['yaw'])
            ox, oy = lx - c['x'], ly - c['y']
            o = (ox * cs - oy * sn, ox * sn + oy * cs, hz)
            d = (dx * cs - dy * sn, dx * sn + dy * cs, dz)
            tmin = np.full(dx.shape, -np.inf); tmax = np.full(dx.shape, np.inf); face = np.zeros(dx.shape, np.int8)
            for axis, (oo, dd, lo, hi) in enumerate(((o[0], d[0], -half, half), (o[1], d[1], -half, half), (o[2], d[2], 0, 2 * half))):
                with np.errstate(divide='ignore', invalid='ignore'):
                    t1 = (lo - oo) / dd; t2 = (hi - oo) / dd
                tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
                bigger = tn > tmin
                face = np.where(bigger, axis, face)
                tmin = np.where(bigger, tn, tmin); tmax = np.minimum(tmax, tf)
            hit = (tmax >= tmin) & (tmin > 0) & (tmin < depth)
            if not hit.any():
                continue
            base = np.array(self.cfg['cube_bgr'][c['color']], np.float32)
            shade = np.choose(face, [0.82, 0.70, 1.0]).astype(np.float32)
            col = np.clip(base[None, None, :] * shade[..., None], 0, 255).astype(np.uint8)
            img[hit] = col[hit]
            depth = np.where(hit, tmin, depth)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        light = float(self.cfg.get('brightness', 1.0))   # 1.0 = 평소, 0.6 = 어두운 저녁 실내
        if light != 1.0:
            img = np.clip(img.astype(np.float32) * light, 0, 255).astype(np.uint8)
        vign = self.cfg.get('vignette', 0.25)
        if vign:
            yy, xx = np.mgrid[0:H, 0:W]
            fall = 1 - vign * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
            img = np.clip(img * fall[..., None], 0, 255).astype(np.uint8)
        return img

    def _camera(self):
        period = 1.0 / float(self.cfg.get('camera_fps', 15))
        while self.running:
            t0 = time.monotonic()
            try:
                frame = self.render()
                self.frame = frame; self.frame_time = time.time()
                for cb in list(self.observers):
                    try:
                        cb({'new': frame, 'name': 'value'})
                    except Exception:
                        pass
            except Exception as error:
                self.events.append((time.time(), '렌더 오류: ' + str(error)))
                time.sleep(0.5)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    # ---------------- 위에서 본 화면 ----------------
    def top_view(self, width=760):
        scale = width / float(self.map_w)
        img = cv2.resize(self.map_img, (width, int(self.map_h * scale)), interpolation=cv2.INTER_AREA)
        def p(x, y):
            u, v = self.mm_to_px(x, y); return int(u * scale), int(v * scale)
        with self.lock:
            cubes = [dict(c) for c in self.cubes]; x, y, th = self.x, self.y, self.th
            pan = self.pan_deg(); tip = self.tip(); carried = self.carried is not None
            trail = list(self.trail)
        if len(trail) > 1:
            cv2.polylines(img, [np.array([p(a, b) for a, b in trail], np.int32)], False, (0, 150, 255), 1)
        with self.lock:
            pass
        z = self.drop_px
        cv2.rectangle(img, (int(z[0] * scale), int(z[1] * scale)), (int(z[2] * scale), int(z[3] * scale)), (0, 160, 255), 1)
        for c in cubes:
            half = 20 / self.mm_per_px * scale
            cu, cv_ = p(c['x'], c['y'])
            col = tuple(int(v) for v in self.cfg['cube_bgr'][c['color']])
            cv2.rectangle(img, (int(cu - half), int(cv_ - half)), (int(cu + half), int(cv_ + half)), col, -1)
            cv2.rectangle(img, (int(cu - half), int(cv_ - half)), (int(cu + half), int(cv_ + half)), (0, 0, 0), 1)
        # 로봇 (11/27 CAD 위에서 본 도면 기준: 궤도 2개, 본체, 팬 축 위 팔·집게)
        R = self.cfg['robot']
        def poly(pts, color, fill=True, width=1, ox=0.0, oy=0.0, ang=None):
            a_ = th if ang is None else ang
            c_, s_ = math.cos(a_), math.sin(a_)
            q = [p(ox + u * c_ - v * s_, oy + u * s_ + v * c_) for u, v in pts]
            arr = np.array(q, np.int32)
            if fill:
                cv2.fillPoly(img, [arr], color, lineType=cv2.LINE_AA)
            cv2.polylines(img, [arr], True, (30, 30, 30), width, lineType=cv2.LINE_AA)
        def rect(cx_, cy_, ln, wd):
            return [(cx_ + ln / 2, cy_ + wd / 2), (cx_ + ln / 2, cy_ - wd / 2), (cx_ - ln / 2, cy_ - wd / 2), (cx_ - ln / 2, cy_ + wd / 2)]
        tl, tw, gap = R['track_len_mm'], R['track_w_mm'], R['track_gap_mm']
        for side_ in (1, -1):
            poly(rect(0, side_ * gap / 2, tl, tw), (70, 70, 70), ox=x, oy=y)
        poly(rect(R.get('body_fwd_mm', 0), 0, R['body_len_mm'], R['body_w_mm']), (190, 190, 190), ox=x, oy=y)
        ax, ay = self.pan_axis(); phi = th - math.radians(pan)
        # 팬 위 카메라·어깨 블록
        poly(rect(5, 0, 50, 46), (60, 60, 60), ox=ax, oy=ay, ang=phi)
        # 팔(팬 축 -> 팔 끝)과 집게
        reach = math.hypot(tip[0] - ax, tip[1] - ay)
        poly(rect(reach / 2, 0, max(reach, 10), 18), (220, 130, 60), ox=ax, oy=ay, ang=phi)
        open_ = max(0.0, min(1.0, (self.gripper_deg() + 90) / 90.0))
        jaw = 12 + 18 * open_
        for side_ in (1, -1):
            poly([(reach - 10, side_ * 8), (reach + 38, side_ * jaw), (reach + 38, side_ * (jaw + 7)), (reach - 10, side_ * 16)],
                 (60, 160, 235), ox=ax, oy=ay, ang=phi)
        # 진행 방향 표시, 카메라 시야
        cv2.arrowedLine(img, p(x - tl * 0.3 * math.cos(th), y - tl * 0.3 * math.sin(th)), p(x + tl * 0.45 * math.cos(th), y + tl * 0.45 * math.sin(th)),
                        (0, 0, 230), 2, tipLength=0.35)
        cv2.line(img, p(ax, ay), p(ax + 260 * math.cos(phi), ay + 260 * math.sin(phi)), (255, 120, 0), 1, lineType=cv2.LINE_AA)
        cv2.circle(img, p(tip[0], tip[1]), 3, (0, 200, 0) if carried else (0, 120, 255), -1)
        return img


_WORLD = None


def get_world(config_path=None):
    global _WORLD
    if _WORLD is None:
        _WORLD = World(config_path)
    return _WORLD
