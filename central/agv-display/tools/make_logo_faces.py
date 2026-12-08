"""대기 화면 로고(블록으로 쌓은 AGV) 면 목록 생성 -> qml/logo_faces.js

차체는 층(z)마다 뒤쪽 줄부터 한 줄씩 그리도록 줄 단위로 묶고, 각 층은 '그 층이 맨 위일 때' 모양(윗면 포함)으로 넣는다.
그리퍼 왼쪽/오른쪽, 라임 블록은 따로 넣어서 QML에서 움직인다.
  python tools/make_logo_faces.py
"""
import json, math
from pathlib import Path

W, BD, BH = 16, 10, 8          # 차체 가로, 안쪽, 높이(층)
YAW, PITCH = 25, 30
CS, GAP = 7.0, 1.2             # 라임 블록 한 변, 그리퍼와 틈
ZT = 2 + BH - 1                # 차체 맨 윗층

def voxels():
    body, grip = {}, {}
    for x in range(W):
        for y in range(BD):
            for z in range(2, ZT + 1):
                corner = (x in (0, W - 1) and z in (2, 3, ZT - 1, ZT)) or (x in (1, W - 2) and z in (2, ZT))
                if not corner: body[(x, y, z)] = 1
    for x0 in (2, 11):
        for x in range(x0, x0 + 3):
            for y in (0, BD - 1):
                for z in (0, 1):
                    if not ((x == x0 or x == x0 + 2) and z == 0): body[(x, y, z)] = 1
    for x in range(W):
        off = abs(x + 0.5 - 8)
        if off > 5.5 or off < 1: continue
        base = ZT + 1 + int((off - 1) // 2)
        for z in range(base, base + 2):
            for y in (BD // 2 - 1, BD // 2): grip[(x, y, z)] = 1
    stripe = {(x, 0, 2 + BH // 2) for x in range(5, 11)}
    return body, grip, stripe

th, ph = math.radians(YAW), math.radians(PITCH)
def cam(p):
    x, y, z = p; x -= 8; y -= BD / 2
    xr = x * math.cos(th) + y * math.sin(th); yr = -x * math.sin(th) + y * math.cos(th)
    return xr, -z * math.cos(ph) - yr * math.sin(ph), yr * math.cos(ph) - z * math.sin(ph)
def seen(n):
    nx, ny, nz = n; nyr = -nx * math.sin(th) + ny * math.cos(th)
    return -nyr * math.cos(ph) + nz * math.sin(ph) > 1e-6

DARK = ('#3A4252', '#242A36', '#1C212B')
def vox_faces(x, y, z, solid, stripe, top_always):
    out = []
    defs = [((0, 0, 1), [(x, y, z + 1), (x + 1, y, z + 1), (x + 1, y + 1, z + 1), (x, y + 1, z + 1)], 0),
            ((0, -1, 0), [(x, y, z), (x + 1, y, z), (x + 1, y, z + 1), (x, y, z + 1)], 1),
            ((1, 0, 0), [(x + 1, y, z), (x + 1, y + 1, z), (x + 1, y + 1, z + 1), (x + 1, y, z + 1)], 2),
            ((-1, 0, 0), [(x, y, z), (x, y + 1, z), (x, y + 1, z + 1), (x, y, z + 1)], 2)]
    for n, q, i in defs:
        if not seen(n): continue
        nb = (x + n[0], y + n[1], z + n[2])
        if nb in solid and not (i == 0 and top_always): continue
        col, ln = DARK[i], '#3A4252'
        if i == 1 and (x, y, z) in stripe: col, ln = '#A4F34B', '#76B52A'
        out.append((q, col, ln))
    return out

def cargo_faces():
    rot = math.radians(45 + YAW); cx, cy = 8, BD / 2
    zb = 2 + BH + 2 + GAP + 1.0; sub = CS / 3
    def cpt(u, v, w):
        u -= CS / 2; v -= CS / 2
        return (cx + u * math.cos(rot) - v * math.sin(rot), cy + u * math.sin(rot) + v * math.cos(rot), zb + w)
    LIME = ('#B8F66A', '#A4F34B', '#86C934'); out = []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                c = lambda a, b, e: cpt(i * sub + a * sub, j * sub + b * sub, k * sub + e * sub)
                for n, q, nb in [((0, 0, 1), [c(0, 0, 1), c(1, 0, 1), c(1, 1, 1), c(0, 1, 1)], (i, j, k + 1)),
                                 ((0, -1, 0), [c(0, 0, 0), c(1, 0, 0), c(1, 0, 1), c(0, 0, 1)], (i, j - 1, k)),
                                 ((1, 0, 0), [c(1, 0, 0), c(1, 1, 0), c(1, 1, 1), c(1, 0, 1)], (i + 1, j, k)),
                                 ((-1, 0, 0), [c(0, 0, 0), c(0, 1, 0), c(0, 1, 1), c(0, 0, 1)], (i - 1, j, k)),
                                 ((0, 1, 0), [c(0, 1, 0), c(1, 1, 0), c(1, 1, 1), c(0, 1, 1)], (i, j + 1, k))]:
                    if all(0 <= t < 3 for t in nb): continue
                    wn = (n[0] * math.cos(rot) - n[1] * math.sin(rot), n[0] * math.sin(rot) + n[1] * math.cos(rot), n[2])
                    if not seen(wn): continue
                    shade = LIME[0] if n[2] else (LIME[1] if wn[0] * math.cos(th) + wn[1] * math.sin(th) < 0 else LIME[2])
                    out.append((q, shade, '#76B52A'))
    return out

def main():
    body, grip, stripe = voxels()
    depth = lambda f: -sum(cam(p)[2] for p in f[0]) / 4
    rows = []
    for z in sorted({k[2] for k in body}):
        for y in sorted({k[1] for k in body if k[2] == z}, reverse=True):
            fs = []
            for x in sorted(k[0] for k in body if k[1] == y and k[2] == z):
                fs += vox_faces(x, y, z, body, stripe, True)
            rows.append(sorted(fs, key=depth))
    jl, jr = [], []
    for (x, y, z) in grip:
        (jl if x < 8 else jr).extend(vox_faces(x, y, z, grip, stripe, False))
    jl.sort(key=depth); jr.sort(key=depth)
    cargo = sorted(cargo_faces(), key=depth)
    allpts = [cam(p) for grp in rows + [jl, jr, cargo] for f in grp for p in f[0]]
    minx = min(p[0] for p in allpts); miny = min(p[1] for p in allpts)
    maxx = max(p[0] for p in allpts); maxy = max(p[1] for p in allpts)
    S = 290 / (maxy - miny)
    P = lambda p: (round((cam(p)[0] - minx) * S, 1), round((cam(p)[1] - miny) * S, 1))
    enc = lambda grp: [[c for p in f[0] for c in P(p)] + [f[1], f[2]] for f in grp]
    a, b = cam((1, 0, 0)), cam((0, 0, 0))                 # 그리퍼가 벌어지는 방향 (차체 가로축)
    data = dict(w=round((maxx - minx) * S, 1), h=round((maxy - miny) * S, 1),
                rows=[enc(r) for r in rows], jawL=enc(jl), jawR=enc(jr), cargo=enc(cargo),
                jawDX=round((a[0] - b[0]) * S, 2), jawDY=round((a[1] - b[1]) * S, 2))
    out = Path(__file__).resolve().parent.parent / 'qml' / 'logo_faces.js'
    out.write_text('.pragma library\n// tools/make_logo_faces.py 로 만든 파일 (직접 고치지 말 것)\nvar LOGO = '
                   + json.dumps(data, separators=(',', ':'), ensure_ascii=False) + ';\n', encoding='utf-8')
    print(out, len(rows), 'rows', sum(len(r) for r in rows), 'body faces', len(jl) + len(jr), 'grip', len(cargo), 'cargo')

if __name__ == '__main__':
    main()
