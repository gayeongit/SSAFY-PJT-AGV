import QtQuick

// 배치 화면 오른쪽: 필요한 블록, 준비 상태, 길게 눌러 시작
Item {
    id: bp
    width: 282; height: 416
    property var store
    property var layout
    signal start()

    readonly property var need: {
        var n = {red: 0, blue: 0, green: 0}
        for (var r = 0; r < 3; r++) for (var c = 0; c < 3; c++) if (layout[r][c]) n[layout[r][c]]++
        return n
    }
    readonly property int total: need.red + need.blue + need.green
    readonly property string why: {
        var s = store
        if (!s.online) return s.offlineReason === "운영자 키가 맞지 않음" ? "운영자 키가 맞지 않아요" : "서버에 연결되지 않았어요"
        if (s.open) return "진행 중인 작업이 있어요"
        if (!total) return "탑에 블록을 하나 이상 얹어 주세요"
        for (var i = 0; i < Theme.colors.length; i++) {
            var c = Theme.colors[i]
            if (need[c] > s.stock[c]) return Theme.name(c) + " 재고가 " + (need[c] - s.stock[c]) + "개 부족해요"
        }
        if (!s.stockTrusted) return "공급 재고 확인 필요 · 젯봇 칸별 재고에서 '확인 완료'"
        if (!s.supplier.online || !s.supplier.ready) return "공급 AGV 준비가 안 됐어요"
        if (!s.collector.online || !s.collector.ready) return "쌓기 AGV 준비가 안 됐어요"
        if (s.blockers.length) return s.blockers[0].text + (s.blockers[0].fix ? " · " + s.blockers[0].fix : "")
        return ""
    }

    Text { x: 20; y: 20; text: "필요한 블록"; color: Theme.sub; font.pixelSize: 13; font.weight: Font.Medium }
    Text { x: 262 - width; y: 20; text: "총 " + bp.total + "개"; color: Theme.muted; font.pixelSize: 13 }

    Repeater {
        model: Theme.colors
        Item {
            x: 20; y: 52 + index * 46; width: 242; height: 36
            readonly property bool lacking: bp.need[modelData] > bp.store.stock[modelData]
            Rectangle { anchors.verticalCenter: parent.verticalCenter; width: 16; height: 16; radius: 8; color: Theme.blockColor(modelData) }
            Text { x: 28; anchors.verticalCenter: parent.verticalCenter; text: Theme.name(modelData); color: Theme.ink; font.pixelSize: 17 }
            Text {
                x: 170 - width; anchors.verticalCenter: parent.verticalCenter
                text: bp.need[modelData]; color: bp.need[modelData] ? Theme.ink : Theme.faint
                font.pixelSize: 24; font.weight: Font.Medium; font.features: {"tnum": 1}
            }
            Text {
                x: 242 - width; anchors.verticalCenter: parent.verticalCenter
                text: "재고 " + bp.store.stock[modelData]; color: parent.lacking ? Theme.bad : Theme.muted; font.pixelSize: 13
            }
        }
    }
    Rectangle { x: 20; y: 196; width: 242; height: 1; color: Theme.line }

    Column {
        x: 20; y: 212; spacing: 10
        Repeater {
            model: [
                {ok: bp.store.supplier.online && bp.store.supplier.ready, t: "공급 AGV 준비", f: "공급 AGV 준비 안 됨"},
                {ok: bp.store.collector.online && bp.store.collector.ready, t: "쌓기 AGV 준비", f: "쌓기 AGV 준비 안 됨"},
                {ok: !(bp.store.st && bp.store.st.zone && bp.store.st.zone.owner), t: "인계 칸 비어 있음", f: "인계 칸 사용 중"}
            ]
            Row {
                spacing: 10
                Rectangle {
                    width: 20; height: 20; radius: 10; color: modelData.ok ? Theme.okBg : Theme.warnBg
                    Text { anchors.centerIn: parent; text: modelData.ok ? "✓" : "!"; color: modelData.ok ? Theme.ok : Theme.warn; font.pixelSize: 12; font.weight: Font.Bold }
                }
                Text { text: modelData.ok ? modelData.t : modelData.f; color: modelData.ok ? Theme.sub : Theme.warn; font.pixelSize: 14 }
            }
        }
    }

    Text {
        x: 20; y: 318; width: 242; wrapMode: Text.WordWrap; maximumLineCount: 2; elide: Text.ElideRight
        text: bp.store.alert || bp.why; color: bp.store.alert ? Theme.alert : Theme.warn; font.pixelSize: 13
    }
    HoldButton {
        x: 20; y: 340; width: 242; height: 56; radius: 28
        solid: true; tone: Theme.ink; holdMs: 1000
        ready: bp.why === ""
        label: ready ? "길게 눌러 시작" : "시작할 수 없음"
        onActivated: bp.start()
    }
}
