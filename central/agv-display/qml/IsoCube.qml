import QtQuick
import QtQuick.Shapes

// 탑 안의 블록 1칸. Tower 전체 크기를 덮고, 자기 면 3개만 그린다.
// mode: none | solid | ghost (놓을 수 있는 빈 자리/아직 안 온 블록) | target (지금 오고 있는 블록)
Item {
    id: cube
    property real s: 58
    property int c: 0
    property int l: 0
    property string col: "red"
    property string mode: "none"
    property bool editable: false
    property bool animateDrop: true
    property string _prev: "none"

    readonly property real a: s * 0.866
    readonly property real b: s * 0.5
    function pt(x, y, z) { return Qt.point(a + (x - y) * a, 3 * s + (x + y) * b - z * s) }
    function face(i) {
        var f = i === 0 ? [pt(c, 0, l + 1), pt(c + 1, 0, l + 1), pt(c + 1, 1, l + 1), pt(c, 1, l + 1)]
              : i === 1 ? [pt(c, 1, l), pt(c + 1, 1, l), pt(c + 1, 1, l + 1), pt(c, 1, l + 1)]
              : [pt(c + 1, 0, l), pt(c + 1, 1, l), pt(c + 1, 1, l + 1), pt(c + 1, 0, l + 1)]
        return f.concat([f[0]])
    }
    // 12/09: 놓인 블록(solid)은 PlasticFaces 로 그리고, 아래 선 도형은 누르기 판정용으로만 둔다
    readonly property real gapE: 0.04
    function plasticFaces() {
        var x0 = c + gapE, x1 = c + 1 - gapE, y0 = gapE, y1 = 1 - gapE, z0 = l + gapE, z1 = l + 1 - gapE
        return [[pt(x0, y0, z1), pt(x1, y0, z1), pt(x1, y1, z1), pt(x0, y1, z1)],
                [pt(x0, y1, z0), pt(x1, y1, z0), pt(x1, y1, z1), pt(x0, y1, z1)],
                [pt(x1, y0, z0), pt(x1, y1, z0), pt(x1, y1, z1), pt(x1, y0, z1)]]
    }
    function fill(i) {
        if (mode === "solid") return "transparent"
        if (mode === "target") return Qt.alpha(Theme.block[col][1], i === 0 ? 0.28 : 0.14)
        if (mode === "slot") return Qt.alpha(Theme.block[col][1], i === 0 ? 0.14 : 0.03)
        return i === 0 ? Qt.alpha(Theme.floor, 0.45) : Qt.alpha("#FFFFFF", 0.02)
    }
    // slot: 배치 화면에서 지금 고른 색을 얹을 수 있는 자리
    readonly property color stroke: mode === "solid" ? "transparent" : (mode === "target" || mode === "slot") ? Qt.alpha(Theme.block[col][1], mode === "slot" ? 0.7 : 1) : Theme.trackDash
    readonly property int style: mode === "solid" ? ShapePath.SolidLine : ShapePath.DashLine

    visible: mode !== "none"
    property real dy: 0
    transform: Translate { y: cube.dy }

    onModeChanged: {
        if (mode === "solid" && (_prev === "target" || _prev === "ghost" || _prev === "slot") && animateDrop) drop.restart()
        _prev = mode
    }
    NumberAnimation { id: drop; target: cube; property: "dy"; from: -cube.s * 1.3; to: 0; duration: 650; easing.type: Easing.OutBounce }
    // 아래 블록이 빠져서 위 블록이 한 칸 내려올 때
    function fall() { drop.stop(); fallAnim.restart() }
    NumberAnimation { id: fallAnim; target: cube; property: "dy"; from: -cube.s; to: 0; duration: 420; easing.type: Easing.OutBounce }

    SequentialAnimation on opacity {
        running: cube.mode === "target"; loops: Animation.Infinite
        onRunningChanged: if (!running) cube.opacity = 1
        NumberAnimation { to: 0.35; duration: 600; easing.type: Easing.InOutQuad }
        NumberAnimation { to: 1; duration: 600; easing.type: Easing.InOutQuad }
    }

    PlasticFaces {
        anchors.fill: parent
        visible: cube.mode === "solid"
        s: cube.s
        base: Theme.block[cube.col] ? Theme.block[cube.col][1] : Theme.faint
        f: cube.mode === "solid" ? cube.plasticFaces() : []
    }
    Shape {
        id: shp
        anchors.fill: parent
        containsMode: Shape.FillContains
        ShapePath {
            fillColor: cube.fill(0); strokeColor: cube.stroke; strokeWidth: 1.4
            strokeStyle: cube.style; dashPattern: [3, 3]; joinStyle: ShapePath.RoundJoin
            PathPolyline { path: cube.face(0) }
        }
        ShapePath {
            fillColor: cube.fill(1); strokeColor: cube.stroke; strokeWidth: 1.4
            strokeStyle: cube.style; dashPattern: [3, 3]; joinStyle: ShapePath.RoundJoin
            PathPolyline { path: cube.face(1) }
        }
        ShapePath {
            fillColor: cube.fill(2); strokeColor: cube.stroke; strokeWidth: 1.4
            strokeStyle: cube.style; dashPattern: [3, 3]; joinStyle: ShapePath.RoundJoin
            PathPolyline { path: cube.face(2) }
        }
    }
    containmentMask: shp
}
