import QtQuick

// 12/09: 블록 한 개 (NEXT, 상세 화면 재고, 합계). s = 블록 한 변, 크기는 탑의 블록과 같은 비율
Item {
    id: bk
    property real s: 16
    property string col: "red"
    readonly property real a: s * 0.866
    readonly property real b: s * 0.5
    width: 2 * a; height: 2 * s
    function pt(x, y, z) { return Qt.point(a + (x - y) * a, s + (x + y) * b - z * s) }
    readonly property real e: 0.02
    PlasticFaces {
        anchors.fill: parent
        s: bk.s
        base: Theme.block[bk.col] ? Theme.block[bk.col][1] : Theme.faint
        f: {
            var x0 = bk.e, x1 = 1 - bk.e, z0 = bk.e, z1 = 1 - bk.e
            return [[bk.pt(x0, x0, z1), bk.pt(x1, x0, z1), bk.pt(x1, x1, z1), bk.pt(x0, x1, z1)],
                    [bk.pt(x0, x1, z0), bk.pt(x1, x1, z0), bk.pt(x1, x1, z1), bk.pt(x0, x1, z1)],
                    [bk.pt(x1, x0, z0), bk.pt(x1, x1, z0), bk.pt(x1, x1, z1), bk.pt(x1, x0, z1)]]
        }
    }
}
