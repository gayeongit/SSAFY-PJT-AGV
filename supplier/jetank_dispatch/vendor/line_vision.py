# -*- coding: utf-8 -*-
"""
JETANK 라인 주행용 비전 모듈 (1단계: 튜닝 / 2단계 이후: 주행에서 그대로 재사용)

Jetson Nano 기본 이미지(Python 3.6, OpenCV 4.1) 기준으로 작성.
  - f-string 외 3.7+ 문법 안 씀 (dataclass, walrus 등 X)

처리 흐름
  1) ROI(화면 아래쪽)만 사용
  2) 흰색(밝고 채도 낮음) 덩어리들의 볼록 껍질 = "맵 영역"  -> 맵 밖 사람/바닥/책상 차단
  3) 맵 영역 안에서 "어둡고 채도 낮은" 픽셀 = 검은 선    -> 보라/파랑 구역은 채도로 걸러짐
  4) 가로 띠(가까움 -> 멂) 마다 선 덩어리(blob) 찾기       -> 2개 이상이면 갈림길/교차
"""
import copy
import json
import os

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 기본 설정 (agv_config.json 이 있으면 그 값이 우선)
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # 서보 보정: 팬 0 이 정면이 아니라서 "진짜 정면"이 되는 1번 서보 각도. 놓기 팀과 공유
    "calib": {"pan_center": 0.0},
    # 주행 자세: 출발 전 항상 이 자세로. 팔은 TTLServo.xyInput(arm_x, arm_y)
    # pan 은 진짜 정면 기준 (실제 명령 = calib.pan_center + pan)
    "drive_pose": {"pan": 0, "arm_x": 100, "arm_y": 0, "tilt": 10},
    # 주행용 카메라 해상도 (4:3 유지 -> 원본 비율 그대로라 왜곡 없음)
    "camera": {"width": 320, "height": 240},
    "vision": {
        # ROI: 화면 높이 비율. 이 범위 밖은 아예 안 봄
        "roi_top": 0.40,
        "roi_bottom": 1.00,     # 그리퍼가 화면 아래에 걸리면 0.9 처럼 줄이기
        # 맵(흰 종이) 판정
        "map_s_max": 60,        # 채도 이하
        "map_v_min": 130,       # 명도 이상 (절대 하한)
        "map_v_rel": 0.75,      # 화면에서 가장 밝은 흰색(95백분위) x 이 비율 이상만 맵. 밝은 카펫/바닥 걸러냄
        "map_min_area": 0.02,   # ROI 면적 대비 이보다 작은 흰 덩어리는 무시
        "map_bridge_px": 15,    # 선 때문에 끊긴 흰 영역을 이어붙이는 거리(px). 화면 아래 선 폭보다 약간 크게
        # 검은 선 판정 (대비 기반): 주변 바탕 밝기 x line_ratio 보다 어두우면 선
        #   -> 조명/자동노출/반사로 선이 회색으로 떠도 바탕 대비로 잡음. 큰 그림자는 바탕도 같이 어두워져서 무시됨
        "line_ratio": 0.72,     # 바탕 대비 이 비율보다 어두우면 선 (선이 끊기면 ↑, 잡티가 선으로 잡히면 ↓)
                                # 실측: 흰 바탕 위 선 ~0.41, 초록/보라 구역 위 선 ~0.62, 카펫 ~0.8, 구역 색 ~0.96
        "bg_kernel": 51,        # 바탕 밝기 추정 창 크기(px). 화면 속 가장 굵은 선 폭(교차점 포함)보다 크게
        "line_v_max": 150,      # 절대 상한: 이보다 밝으면 대비가 커도 선 아님 (안전장치)
        "line_s_max": 100,      # 채도 이하 (보라/파랑 구역 제외용)
        # 띠: 중심 y(화면 높이 비율), 가까운 것 -> 먼 것 순서
        "bands": [0.92, 0.75, 0.58],
        "band_h": 0.06,
        "min_blob_px": 25,      # 띠 안에서 이보다 작은 덩어리는 노이즈
        "merge_gap_px": 6,      # 좌우 간격이 이 이하인 조각은 같은 선으로 합침
        # 12/01 어두운 조명 보정: 흰 종이 밝기(무채색 95백분위)가 기준보다 어두우면 화면 명도를 그만큼 올려서
        # 칸 색·맵 판정을 보정 당시 밝기로 맞춤. 평소(실물 사진 452장 종이 밝기 201~227, 중앙 218)에는 거의 1배.
        "paper_v_ref": 205,     # 칸 색을 잰 조명에서의 흰 종이 밝기
        "gain_max": 1.8,        # 최대 몇 배까지 밝게 볼지 (맵이 안 보일 때 과하게 올리지 않게)
    },
    # 정차 구역 색 (sample_color 로 채움). red 처럼 H가 0/180을 넘나들면 lower[0] > upper[0]
    "colors": {},
}

CONFIG_NAME = "agv_config.json"


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=CONFIG_NAME):
    if os.path.exists(path):
        with open(path, "r") as f:
            saved = json.load(f)
        vis = saved.get("vision", {})
        if "line_ratio" not in vis and "line_v_max" in vis:
            # 예전(고정 임계값) 설정: line_v_max=80 이 대비 방식의 안전 상한으로 남으면 선이 또 끊김 -> 버림
            vis.pop("line_v_max")
        return _merge(DEFAULT_CONFIG, saved)
    return copy.deepcopy(DEFAULT_CONFIG)


def save_config(cfg, path=CONFIG_NAME):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 핵심 분석
# ---------------------------------------------------------------------------
def _find_contours(mask):
    # OpenCV 3.x(3개 반환) / 4.x(2개 반환) 모두 대응
    res = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return res[0] if len(res) == 2 else res[1]


def white_v_min(roi_hsv, v):
    """맵 흰색 명도 기준 = max(절대 하한, 화면 속 가장 밝은 무채색 x map_v_rel).
    밝은 카펫(맵의 ~60%)은 빠지고, 맵이 조금 어두운 곳은 그대로 맵으로 남음."""
    low_s = roi_hsv[..., 1] <= v["map_s_max"]
    vals = roi_hsv[..., 2][low_s]
    if vals.size < 50:
        return int(v["map_v_min"])
    return int(max(v["map_v_min"], v.get("map_v_rel", 0.0) * np.percentile(vals, 95)))


def map_region(hsv, v, h, w):
    """ROI 안의 흰 덩어리들 -> 볼록 껍질 마스크(0/255).

    맵은 로봇 바로 앞(화면 아래)에 깔려 있으므로, 화면 아래쪽과 이어진 흰 덩어리만 맵으로 인정.
    선이 흰 영역을 좌우로 갈라놓으므로 map_bridge_px 만큼 팽창시켜 이어 붙인 뒤 판단.
    -> 멀리 보이는 흰 벽/책상/종이는 바닥(회색) 띠로 끊겨 있어서 제외됨.
    """
    y0 = int(v["roi_top"] * h)
    y1 = int(v["roi_bottom"] * h)
    region = np.zeros((h, w), np.uint8)
    if y1 <= y0:
        return region, y0, y1

    roi = hsv[y0:y1]
    white = cv2.inRange(roi, (0, 0, white_v_min(roi, v)), (180, v["map_s_max"], 255))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # 맵 위 색 구역(주황/노랑...)도 맵의 일부: 정차 구역이 화면 아래를 꽉 채워도 그 안의 선을 봐야 함
    colored = cv2.inRange(roi, (0, v["map_s_max"] + 1, 60), (180, 255, 255))
    colored = cv2.morphologyEx(colored, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    paper = cv2.bitwise_or(white, colored)
    k = max(1, int(v["map_bridge_px"]))
    grown = cv2.dilate(paper, np.ones((k, k), np.uint8))
    n, labels, _, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    bottom = labels[int(labels.shape[0] * 0.85):]
    keep_ids = [i for i in np.unique(bottom) if i != 0]
    if keep_ids:
        lut = np.zeros(n, np.uint8)          # numpy 버전 상관없이 동작하는 라벨 선택
        lut[keep_ids] = 255
        paper = cv2.bitwise_and(paper, lut[labels])
    else:
        paper[:] = 0

    min_area = v["map_min_area"] * roi.shape[0] * roi.shape[1]
    pts = [c for c in _find_contours(paper) if cv2.contourArea(c) >= min_area]
    if pts:
        hull = cv2.convexHull(np.vstack(pts))
        sub = np.zeros(white.shape, np.uint8)
        cv2.fillConvexPoly(sub, hull, 255)
        region[y0:y1] = sub
    return region, y0, y1


def line_mask(hsv, v, region, roi=None):
    """맵 영역 안에서 '주변 바탕보다 충분히 어둡고 채도 낮은' 픽셀 = 선.

    바탕 밝기 = V 채널을 bg_kernel 크기로 closing (선처럼 가는 어두운 것을 지운 밝기 지도).
    """
    h = hsv.shape[0]
    y0, y1 = roi if roi else (0, h)
    out = np.zeros(hsv.shape[:2], np.uint8)
    if y1 <= y0:
        return out
    sub = hsv[y0:y1]
    V = sub[..., 2]
    k = int(v["bg_kernel"]) | 1
    bg = cv2.morphologyEx(V, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    dark = V.astype(np.float32) < bg.astype(np.float32) * float(v["line_ratio"])
    dark &= V <= v["line_v_max"]
    dark &= sub[..., 1] <= v["line_s_max"]
    m = dark.astype(np.uint8) * 255
    m = cv2.bitwise_and(m, region[y0:y1])
    out[y0:y1] = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return out


def band_rows(v, h):
    rows = []
    half = v["band_h"] / 2.0
    for c in v["bands"]:
        y0 = max(int((c - half) * h), int(v["roi_top"] * h))
        y1 = min(int((c + half) * h), int(v["roi_bottom"] * h))
        rows.append((y0, y1))
    return rows


def band_blobs(mask, y0, y1, min_px, merge_gap=6):
    """띠 안의 선 덩어리들. x는 -1(왼쪽 끝) ~ +1(오른쪽 끝).

    한 선이 노이즈/반사로 여러 조각으로 쪼개져 잡히면 갈림길로 착각하므로,
    좌우 간격이 merge_gap(px) 이하인 조각은 하나로 합친다.
    (진짜 갈림길은 먼 띠로 갈수록 벌어지므로 가까운 띠에서 합쳐져도 먼 띠에서 갈라져 보임)
    """
    w = mask.shape[1]
    if y1 <= y0:
        return []
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask[y0:y1], connectivity=8)
    parts = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        left = int(stats[i, cv2.CC_STAT_LEFT])
        parts.append([left, left + int(stats[i, cv2.CC_STAT_WIDTH]) - 1, area, float(cents[i][0]) * area])
    parts.sort(key=lambda p: p[0])

    merged = []
    for p in parts:
        if merged and p[0] - merged[-1][1] <= merge_gap:
            m = merged[-1]
            m[1] = max(m[1], p[1])
            m[2] += p[2]
            m[3] += p[3]
        else:
            merged.append(list(p))

    blobs = []
    for left, right, area, wsum in merged:
        if area < min_px:
            continue
        cx = wsum / area
        blobs.append({
            "cx": cx,
            "x": (cx - w / 2.0) / (w / 2.0),
            "width": right - left + 1,
            "area": area,
        })
    return blobs


def exposure_gain(hsv, v):
    """12/01: 흰 종이가 기준보다 어두운 만큼의 배율 (1 이상). 종이가 안 보이면 1."""
    y0 = int(v["roi_top"] * hsv.shape[0])
    roi = hsv[y0:]
    low_s = roi[..., 1] <= v["map_s_max"]
    vals = roi[..., 2][low_s]
    if vals.size < 50:
        return 1.0
    paper = float(np.percentile(vals, 95))
    if paper <= 0:
        return 1.0
    return float(min(v.get("gain_max", 1.8), max(1.0, v.get("paper_v_ref", 0) / paper)))


def analyze(frame_bgr, v):
    """프레임 하나 분석. 주행 단계에서도 이 결과를 그대로 씀."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gain = exposure_gain(hsv, v)
    if gain > 1.01:
        # 명도만 올림 (색상·채도는 그대로). 칸 색 하한(V)·맵 흰색 하한이 보정 당시 밝기 기준이라서
        hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    region, ry0, ry1 = map_region(hsv, v, h, w)
    black = line_mask(hsv, v, region, (ry0, ry1))

    bands = []
    for (y0, y1) in band_rows(v, h):
        bands.append({"y0": y0, "y1": y1,
                      "blobs": band_blobs(black, y0, y1, v["min_blob_px"], v["merge_gap_px"])})

    # 맵 영역 안에 섞여 들어온 "바닥 같은" 픽셀 비율 (회색: 채도 낮고 맵보다 어두움, 단 선과 그 테두리는 제외)
    # -> 맵 영역이 맵 밖으로 새어 나갔다는 뜻. 0에 가까워야 함
    roi_hsv = hsv[ry0:ry1]
    gray = cv2.inRange(roi_hsv, (0, 0, 0), (180, v["map_s_max"], white_v_min(roi_hsv, v) - 1))
    near_line = cv2.dilate(black[ry0:ry1], np.ones((5, 5), np.uint8))
    gray = cv2.bitwise_and(gray, cv2.bitwise_not(near_line))
    reg = region[ry0:ry1]
    reg_px = max(1, np.count_nonzero(reg))
    leak = float(np.count_nonzero(cv2.bitwise_and(gray, reg))) / reg_px

    roi_px = max(1, (ry1 - ry0) * w)
    return {
        "hsv": hsv,
        "region": region,
        "line": black,
        "bands": bands,
        "roi": (ry0, ry1),
        "map_ratio": float(np.count_nonzero(reg)) / roi_px,
        "leak": leak,
        "line_found": [len(b["blobs"]) > 0 for b in bands],
        "max_blobs": max([len(b["blobs"]) for b in bands] + [0]),
        "gain": gain,
    }


def judge(res, map_min=0.60, leak_max=0.08):
    """스윕 자동 판정.
    통과 = (ROI 대부분이 맵) and (맵 영역이 바닥으로 새지 않음) and (모든 띠에서 선이 보임)
    맵 가장자리 근처(1번, 모서리)에서는 맵 밖이 일부 보이는 게 정상이라 map_min 은 느슨하게.
    leak_max 0.08: 실측에서 맵 가장자리 카펫/구역 반사는 4~7%, 사람 발이 맵 위에 있을 때 11%.
    """
    ok_map = res["map_ratio"] >= map_min and res["leak"] <= leak_max
    ok_line = all(res["line_found"])
    return ok_map and ok_line, ok_map, ok_line


# ---------------------------------------------------------------------------
# 디버그 화면
# ---------------------------------------------------------------------------
_BAND_COLORS = [(0, 0, 255), (0, 200, 255), (0, 255, 0), (255, 128, 0), (255, 0, 255)]


def render_debug(frame_bgr, res, title=None):
    """왼쪽: 원본+오버레이 / 오른쪽: 마스크(회색=맵 영역, 흰색=선)."""
    over = frame_bgr.copy()
    h, w = over.shape[:2]
    ry0, ry1 = res["roi"]

    # ROI 밖은 어둡게
    over[:ry0] = (over[:ry0] * 0.35).astype(np.uint8)
    if ry1 < h:
        over[ry1:] = (over[ry1:] * 0.35).astype(np.uint8)
    cv2.rectangle(over, (0, ry0), (w - 1, ry1 - 1), (0, 255, 255), 1)
    cv2.line(over, (w // 2, ry0), (w // 2, h), (255, 0, 0), 1)

    # 맵 영역 윤곽
    cs = _find_contours(res["region"].copy())
    cv2.drawContours(over, cs, -1, (255, 255, 0), 1)

    mask_vis = cv2.cvtColor((res["region"] // 3), cv2.COLOR_GRAY2BGR)
    mask_vis[res["line"] > 0] = (255, 255, 255)

    for i, b in enumerate(res["bands"]):
        col = _BAND_COLORS[i % len(_BAND_COLORS)]
        for img in (over, mask_vis):
            cv2.rectangle(img, (0, b["y0"]), (w - 1, b["y1"] - 1), col, 1)
        yc = (b["y0"] + b["y1"]) // 2
        for bl in b["blobs"]:
            cv2.circle(over, (int(bl["cx"]), yc), 5, col, -1)
            cv2.circle(mask_vis, (int(bl["cx"]), yc), 5, col, -1)

    ok, ok_map, ok_line = judge(res)
    txt = "map {:.0f}% leak {:.0f}% line {} blobs {}".format(
        res["map_ratio"] * 100, res["leak"] * 100,
        "".join("O" if f else "X" for f in res["line_found"]),
        res["max_blobs"])
    cv2.rectangle(mask_vis, (0, 20), (w, 38), (0, 0, 0), -1)
    cv2.putText(mask_vis, txt, (4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                (0, 255, 0) if ok else (0, 0, 255), 1, cv2.LINE_AA)
    if title:
        cv2.rectangle(over, (0, 20), (w, 38), (0, 0, 0), -1)
        cv2.putText(over, title, (4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([over, mask_vis])


def contact_sheet(items, cols=4, cell_w=320):
    """[(라벨, BGR이미지)] -> 격자 한 장."""
    if not items:
        return np.zeros((40, cell_w, 3), np.uint8)
    cells = []
    for label, img in items:
        s = cell_w / float(img.shape[1])
        im = cv2.resize(img, (cell_w, int(img.shape[0] * s)))
        cv2.rectangle(im, (0, 0), (im.shape[1], 20), (0, 0, 0), -1)
        cv2.putText(im, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(im)
    ch = max(c.shape[0] for c in cells)
    cells = [np.vstack([c, np.zeros((ch - c.shape[0], cell_w, 3), np.uint8)]) for c in cells]
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)


# ---------------------------------------------------------------------------
# 정차 구역 색
# ---------------------------------------------------------------------------
def color_mask(hsv, spec):
    lo, hi = spec["lower"], spec["upper"]
    if lo[0] <= hi[0]:
        return cv2.inRange(hsv, tuple(lo), tuple(hi))
    # 빨강처럼 H가 180->0 으로 넘어가는 경우
    a = cv2.inRange(hsv, (lo[0], lo[1], lo[2]), (180, hi[1], hi[2]))
    b = cv2.inRange(hsv, (0, lo[1], lo[2]), (hi[0], hi[1], hi[2]))
    return cv2.bitwise_or(a, b)


def sample_color(frame_bgr, rect, h_margin=8, sv_margin=40):
    """rect=(x, y, w, h) 안의 색으로 HSV 범위 생성. 5~95 백분위 + 여유."""
    x, y, w, h = rect
    hsv = cv2.cvtColor(frame_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    # H 원형 처리: 빨강은 0과 180 근처로 갈라지므로 90만큼 돌려서 계산
    wrap = np.mean((H < 15) | (H > 165)) > 0.5
    Hc = (H + 90) % 180 if wrap else H
    h_lo = int(np.percentile(Hc, 5)) - h_margin
    h_hi = int(np.percentile(Hc, 95)) + h_margin
    if wrap:
        h_lo, h_hi = (h_lo - 90) % 180, (h_hi - 90) % 180
    else:
        h_lo, h_hi = max(0, h_lo), min(180, h_hi)

    s_lo = max(0, int(np.percentile(S, 5)) - sv_margin)
    v_lo = max(0, int(np.percentile(V, 5)) - sv_margin)
    return {
        "lower": [int(h_lo), int(s_lo), int(v_lo)],
        "upper": [int(h_hi), 255, 255],
        "median": [int(np.median(H)), int(np.median(S)), int(np.median(V))],
    }

