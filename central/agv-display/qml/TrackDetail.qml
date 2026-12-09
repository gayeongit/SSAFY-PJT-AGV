import QtQuick

// 12/09: 트랙 상세 - 판 하나에 맵을 크게, 칸마다 이름 밑에 "블록 ×개수" (젯봇 화면에 등록한 재고)
// 박스 없이 위치 규칙으로 묶고, 확인이 필요한 칸만 주황 표시. 합계는 아래 한 줄.
Rectangle {
    id: td
    property var store
    signal close()
    width: 768; height: 416; radius: 18; color: Theme.panel; border.color: Theme.border
    clip: true

    readonly property var sts: store ? store.stations : ({})
    readonly property bool hasData: Object.keys(sts).length > 0
    function itemsOf(n) {
        var inv = sts[n] && sts[n].inventory ? sts[n].inventory : {}, out = []
        for (var i = 0; i < Theme.colors.length; i++) {
            var c = Theme.colors[i]
            if (inv[c] > 0) out.push({col: c, n: inv[c]})
        }
        return out
    }
    readonly property var totals: {
        var t = {red: 0, blue: 0, green: 0}
        for (var k in sts) {
            if (k === map.drop || !sts[k] || sts[k].role !== "pickup") continue
            for (var c in t) t[c] += (sts[k].inventory && sts[k].inventory[c]) || 0
        }
        return t
    }

    // 12/09: 맵(+칸별 재고)을 판 안에 위아래·좌우 여백이 같게 놓는다. 넘치면 조금 줄인다.
    // 범위는 고정된 것(인계 칸, 적재 구역, 칸, 이름, 아래 칸 재고 줄)으로 잡아서 재고 개수가 바뀌어도 맵이 안 움직인다.
    readonly property real padV: 22
    readonly property real padH: 40
    readonly property rect span: {
        var half = map.off + map.cell / 2
        var top = Math.min(20, map.handC.y - map.hand / 2, map.yt - half - (map.drop !== "orange" ? 42 : 0))
        var bottom = Math.max(map.yb + half + 42, map.handC.y + map.hand / 2)
        var left = Math.min(map.xl - half - 8 - 30, map.handC.x - map.hand / 2)
        var right = Math.max(376 + 78, map.xr + half + 8 + 30, map.handC.x + map.hand / 2)
        return Qt.rect(left, top, right - left, bottom - top)
    }
    readonly property real k: Math.min(1, (height - 2 * padV) / span.height, (width - 2 * padH) / span.width)
    Item {
        id: stage
        width: map.width; height: map.height
        transformOrigin: Item.TopLeft
        scale: td.k
        x: (td.width - td.k * td.span.width) / 2 - td.k * td.span.x
        y: (td.height - td.k * td.span.height) / 2 - td.k * td.span.y

        TrackMap { id: map; store: td.store; showTitle: false }

        // 칸마다: 이름 바로 밑(위 변은 이름 위)에 재고
        Repeater {
            model: map.stations
            Item {
                id: grp
                readonly property var st: modelData
                readonly property point c: map.center(st, map.off)
                readonly property var items: td.itemsOf(st.n)
                readonly property bool warnMe: !!(td.sts[st.n] && td.sts[st.n].needs_check)
                visible: td.hasData && st.n !== map.drop && !!td.sts[st.n] && td.sts[st.n].role === "pickup"
                width: rowc.implicitWidth; height: 20
                x: (st.side === "left" ? c.x - map.cell / 2 - 8 - width : st.side === "right" ? c.x + map.cell / 2 + 8 : c.x - width / 2)
                y: (st.side === "bottom" ? c.y + map.cell / 2 + 22 : st.side === "top" ? c.y - map.cell / 2 - 42 : c.y + 10)
                Row {
                    id: rowc; spacing: 10; anchors.verticalCenter: parent.verticalCenter
                    Repeater {
                        model: grp.items
                        Row {
                            spacing: 3
                            Block { s: 8; col: modelData.col; anchors.verticalCenter: parent.verticalCenter }
                            Text { text: "×" + modelData.n; color: Theme.ink; font.pixelSize: 12; font.weight: Font.Medium; anchors.verticalCenter: parent.verticalCenter }
                        }
                    }
                    Text { visible: grp.items.length === 0 && !grp.warnMe; text: "없음"; color: Theme.faint; font.pixelSize: 12 }
                    AlertMark { visible: grp.warnMe }
                }
            }
        }
    }

    Text {
        x: 20; y: 20; text: "‹  돌아가기"; color: Theme.muted; font.pixelSize: 13
        TapHandler { margin: 16; onTapped: td.close() }   // 글자보다 넓게 눌러도 됨
    }

    // 합계: 아래 한 줄 (오른쪽 안내와 같은 높이)
    Row {
        x: 20; anchors.bottom: parent.bottom; anchors.bottomMargin: 16; spacing: 14
        visible: td.hasData
        Text { text: "합계"; color: Theme.muted; font.pixelSize: 12; anchors.verticalCenter: parent.verticalCenter }
        Repeater {
            model: Theme.colors
            Row {
                spacing: 3; anchors.verticalCenter: parent.verticalCenter
                Block { s: 8; col: modelData; anchors.verticalCenter: parent.verticalCenter }
                Text { text: "×" + td.totals[modelData]; color: td.totals[modelData] > 0 ? Theme.ink : Theme.faint; font.pixelSize: 13; font.weight: Font.Medium; anchors.verticalCenter: parent.verticalCenter }
            }
        }
    }
    Text {
        anchors.right: parent.right; anchors.rightMargin: 18; anchors.bottom: parent.bottom; anchors.bottomMargin: 18
        text: td.hasData ? "젯봇 화면에 등록한 재고 기준" : "칸별 재고를 아직 못 받았어요 (젯봇 연결 확인)"
        color: td.hasData ? Theme.faint : Theme.muted; font.pixelSize: 11
    }
}
