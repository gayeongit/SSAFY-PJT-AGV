import QtQuick
import QtQuick.Shapes

// 12/09: 블록 한 개를 유광 장난감 플라스틱처럼 그린다 (QML 도형만, 그림 파일 없음).
// f: 면 3개 [윗면, 왼쪽 앞면, 오른쪽 앞면], 각각 꼭짓점 4개 (윗면은 뒤-오른쪽-앞-왼쪽 순, 옆면은 아래 2개 -> 위 2개)
// 모서리는 아주 살짝만 깎고, 윗면에 비스듬한 반사 띠와 앞 모서리 빛을 넣는다.
Shape {
    id: pf
    property var f: []
    property color base: "red"
    property real s: 40                       // 블록 한 변 (화면 px)
    readonly property real rr: s * 0.06
    preferredRendererType: Shape.CurveRenderer
    visible: f.length === 3

    function rpath(p, r) {
        if (!p || p.length < 3) return ""
        var n = p.length, d = ""
        function lerp(a, b, k) { return Qt.point(a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k) }
        for (var i = 0; i < n; i++) {
            var A = p[(i + n - 1) % n], B = p[i], C = p[(i + 1) % n]
            var lab = Math.hypot(B.x - A.x, B.y - A.y), lbc = Math.hypot(C.x - B.x, C.y - B.y)
            var s1 = lerp(B, A, Math.min(0.45, r / lab)), s2 = lerp(B, C, Math.min(0.45, r / lbc))
            d += (i === 0 ? "M " : "L ") + s1.x + " " + s1.y + " Q " + B.x + " " + B.y + " " + s2.x + " " + s2.y + " "
        }
        return d + "Z"
    }
    function mix(a, b, k) { return Qt.point(a.x + (b.x - a.x) * k, a.y + (b.y - a.y) * k) }
    readonly property var p0: f.length === 3 ? f[0] : [Qt.point(0, 0), Qt.point(0, 0), Qt.point(0, 0), Qt.point(0, 0)]
    readonly property var p1: f.length === 3 ? f[1] : p0
    readonly property var p2: f.length === 3 ? f[2] : p0

    // 바탕 (세 면이 만나는 꼭짓점 틈 메우기)
    ShapePath {
        strokeColor: "transparent"; fillColor: Qt.darker(pf.base, 1.15)
        PathSvg { path: pf.rpath([pf.p0[0], pf.p0[1], pf.p2[0], pf.p2[1], pf.p1[0], pf.p0[3]], pf.rr) }
    }
    ShapePath { strokeColor: "transparent"; fillGradient: topG; PathSvg { path: pf.rpath(pf.p0, pf.rr) } }
    ShapePath { strokeColor: "transparent"; fillGradient: leftG; PathSvg { path: pf.rpath(pf.p1, pf.rr) } }
    ShapePath { strokeColor: "transparent"; fillGradient: rightG; PathSvg { path: pf.rpath(pf.p2, pf.rr) } }
    ShapePath { strokeColor: "transparent"; fillGradient: sheenG; PathSvg { path: pf.rpath(pf.p0, pf.rr) } }   // 윗면 반사 띠
    ShapePath { strokeColor: "transparent"; fillGradient: shineG; PathSvg { path: pf.rpath(pf.p1, pf.rr) } }   // 앞면 위쪽 광택
    ShapePath {   // 윗면 앞 모서리 빛
        strokeColor: Qt.alpha(Qt.lighter(pf.base, 1.45), 0.85); strokeWidth: Math.max(1, pf.s * 0.04)
        capStyle: ShapePath.RoundCap; joinStyle: ShapePath.RoundJoin; fillColor: "transparent"
        PathPolyline { path: [pf.mix(pf.p0[3], pf.p0[2], 0.18), pf.p0[2], pf.mix(pf.p0[1], pf.p0[2], 0.18)] }
    }
    LinearGradient { id: topG
        x1: pf.p0[0].x; y1: pf.p0[0].y; x2: pf.p0[2].x; y2: pf.p0[2].y
        GradientStop { position: 0; color: Qt.lighter(pf.base, 1.36) }
        GradientStop { position: 1; color: Qt.lighter(pf.base, 1.12) } }
    LinearGradient { id: sheenG
        x1: pf.p0[3].x; y1: pf.p0[3].y; x2: pf.p0[1].x; y2: pf.p0[1].y
        GradientStop { position: 0.10; color: Qt.rgba(1, 1, 1, 0) }
        GradientStop { position: 0.32; color: Qt.rgba(1, 1, 1, 0.22) }
        GradientStop { position: 0.50; color: Qt.rgba(1, 1, 1, 0.05) }
        GradientStop { position: 0.70; color: Qt.rgba(1, 1, 1, 0) } }
    LinearGradient { id: leftG
        x1: pf.p1[3].x; y1: pf.p1[3].y; x2: pf.p1[0].x; y2: pf.p1[0].y
        GradientStop { position: 0; color: Qt.lighter(pf.base, 1.16) }
        GradientStop { position: 0.35; color: pf.base }
        GradientStop { position: 1; color: Qt.darker(pf.base, 1.10) } }
    LinearGradient { id: rightG
        x1: pf.p2[3].x; y1: pf.p2[3].y; x2: pf.p2[1].x; y2: pf.p2[1].y
        GradientStop { position: 0; color: Qt.darker(pf.base, 1.18) }
        GradientStop { position: 1; color: Qt.darker(pf.base, 1.45) } }
    LinearGradient { id: shineG
        x1: pf.p1[3].x; y1: pf.p1[3].y; x2: pf.p1[0].x; y2: pf.p1[0].y
        GradientStop { position: 0; color: Qt.rgba(1, 1, 1, 0.30) }
        GradientStop { position: 0.45; color: Qt.rgba(1, 1, 1, 0) } }
}
