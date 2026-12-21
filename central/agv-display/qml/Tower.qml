import QtQuick
import QtQuick.Shapes

// 3칸 x 3층 탑. cells[slot] = {mode, color}, slot = 층*3 + 칸
Item {
    id: t
    property real s: 58
    property var cells: []
    property bool editable: false
    property bool showFloor: true
    // 실제로 그려진 블록들의 범위 (대기 화면에서 모양을 가운데 맞출 때 씀)
    readonly property rect box: {
        var x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9
        for (var i = 0; i < 9; i++) {
            if (!cells[i] || cells[i].mode === "none") continue
            var c = i % 3, l = Math.floor(i / 3)
            x0 = Math.min(x0, c * a); x1 = Math.max(x1, (c + 2) * a)
            y0 = Math.min(y0, 3 * s + c * b - (l + 1) * s); y1 = Math.max(y1, 3 * s + (c + 2) * b - l * s)
        }
        return x0 > x1 ? Qt.rect(0, 0, width, height) : Qt.rect(x0, y0, x1 - x0, y1 - y0)
    }
    signal slotTapped(int slot)
    function fallAt(slots) { for (var i = 0; i < slots.length; i++) { var c = rep.itemAt(slots[i]); if (c) c.fall() } }

    readonly property real a: s * 0.866
    readonly property real b: s * 0.5
    width: 4 * a
    height: 5 * s

    function pt(x, y, z) { return Qt.point(a + (x - y) * a, 3 * s + (x + y) * b - z * s) }

    Shape {
        anchors.fill: parent
        visible: t.showFloor
        ShapePath {
            fillColor: Theme.floor; strokeColor: "transparent"
            PathPolyline { path: [t.pt(0, 0, 0), t.pt(3, 0, 0), t.pt(3, 1, 0), t.pt(0, 1, 0), t.pt(0, 0, 0)] }
        }
    }
    Repeater {
        id: rep
        model: 9
        IsoCube {
            width: t.width; height: t.height
            s: t.s; c: index % 3; l: Math.floor(index / 3)
            mode: t.cells[index] ? t.cells[index].mode : "none"
            col: t.cells[index] && t.cells[index].color ? t.cells[index].color : "red"
            editable: t.editable
        }
    }
    // 12/08: 칸마다 TapHandler 를 두면 겹친 칸이 한 번에 같이 눌렸다.
    // 탑 전체에서 한 번만 받고, 맨 위에 그려진(가장 앞) 칸 하나만 고른다.
    TapHandler {
        enabled: t.editable
        onTapped: (ev) => {
            for (var i = 8; i >= 0; i--) {
                var c = rep.itemAt(i)
                if (c && c.visible && c.contains(ev.position)) { t.slotTapped(i); return }
            }
        }
    }
}
