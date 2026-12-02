# Extracted definitions from road.source.ipynb

def _band_weights(n):
    # 가까운 띠는 바로 발밑이라 조향엔 조금만, 중간·먼 띠 위주
    return [1.0] if n == 1 else [0.2] + [0.8 / (n - 1)] * (n - 1)

def pick_x(band, prev, policy):
    '''띠 안 선 덩어리 중 따라갈 것 하나 고르기 (갈림길 정책)'''
    bl = band['blobs']
    if not bl:
        return None
    if policy == '왼쪽':
        return bl[0]['x']
    if policy == '오른쪽':
        return bl[-1]['x']
    ref = 0.0 if prev is None else prev
    return min(bl, key=lambda b: abs(b['x'] - ref))['x']

def find_box(res, spec, min_frac=0.015):
    '''목표 색 박스 하나 (맵 영역 안, ROI 안). 검은 선이 박스를 둘로 가르므로 가로로 이어붙인 뒤 가장 큰 덩어리.
    반환: top/bottom(행), cx(px), area, frac(ROI 대비), clipped(ROI 위에 잘림) / 없으면 None'''
    ry0, ry1 = res['roi']
    m = cv2.bitwise_and(lv.color_mask(res['hsv'][ry0:ry1], spec), res['region'][ry0:ry1])
    roi_px = max(1, m.shape[0] * m.shape[1])
    if cv2.countNonZero(m) < min_frac * roi_px:          # 값싼 1차 거름
        return None
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 41), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[k, cv2.CC_STAT_AREA])
    if area < min_frac * roi_px:
        return None
    t = int(stats[k, cv2.CC_STAT_TOP])
    return {'top': ry0 + t, 'bottom': ry0 + t + int(stats[k, cv2.CC_STAT_HEIGHT]) - 1,
            'cx': float(cents[k][0]), 'area': area, 'clipped': t <= 1}

class BoxHold(object):
    '''follow -> approach(박스 보임, 감속) -> [extra(사라진 뒤 추가 전진)] -> 'stop' 이벤트
    -> (호출 쪽이 멈추고 대기한 뒤 finish(color)) -> follow'''

    def __init__(self, colors):
        self.colors = list(colors)
        self.mode = 'follow'
        self.target = None
        self.seen = dict((c, 0) for c in self.colors)
        self.until = {}              # color -> 이 시각까지는 다시 안 셈 (방금 선 박스)
        self.gone = 0
        self.progress = 0.0          # 0 (멀리) ~ 1 (화면 아래): 박스 가장자리 위치
        self.max_progress = 0.0
        self.last_top = None
        self.extra_end = 0.0
        self.box = None

    def step(self, res, now):
        '''한 프레임 처리. 반환 (event, color): None / 'approach' / 'lost' / 'stop' '''
        ry0, ry1 = res['roi']
        if self.mode == 'follow':
            best = None
            for c in self.colors:
                b = None if now < self.until.get(c, 0.0) else find_box(res, CFG['colors'][c], S['min_frac'])
                self.seen[c] = self.seen[c] + 1 if b is not None else 0
                if b is not None and self.seen[c] >= S['confirm'] and (best is None or b['area'] > best[1]['area']):
                    best = (c, b)
            self.box = None
            if best:
                c, b = best
                self.mode, self.target, self.gone, self.max_progress = 'approach', c, 0, 0.0
                self._update(b, ry0, ry1)
                return 'approach', c
            return None, None
        c = self.target
        if self.mode == 'approach':
            b = find_box(res, CFG['colors'][c], S['min_frac'])
            self.box = b
            if b is not None:
                self.gone = 0
                self._update(b, ry0, ry1)
                return None, c
            self.gone += 1
            if self.gone < S['gone_frames']:
                return None, c
            if self.max_progress < S['min_progress']:       # 멀리서 잠깐 보인 가짜
                self.mode, self.seen[c] = 'follow', 0
                return 'lost', c
            if S['extra_s'] > 0:
                self.mode, self.extra_end = 'extra', now + float(S['extra_s'])
                return None, c
            return 'stop', c
        if now >= self.extra_end:                            # extra
            return 'stop', c
        return None, c

    def _update(self, b, ry0, ry1):
        self.last_top = b['top']
        self.progress = 0.0 if b['clipped'] else max(0.0, min(1.0, (b['top'] - ry0) / float(max(1, ry1 - ry0))))
        self.max_progress = max(self.max_progress, self.progress)

    def speed(self, base):
        '''감속: 박스 가장자리가 화면 아래로 내려올수록 base -> approach_speed'''
        if self.mode == 'follow':
            return base
        lo = min(base, float(S['approach_speed']))
        if self.mode == 'extra':
            return lo
        ramp = min(1.0, self.progress / max(0.05, float(S['ramp_to'])))
        return base - (base - lo) * ramp

    def finish(self, c, now):
        self.mode, self.target = 'follow', None
        self.until[c] = now + float(S['cooldown_s'])
        self.seen[c] = 0
