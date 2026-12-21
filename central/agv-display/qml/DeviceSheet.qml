import QtQuick

// 상단 로봇 알약을 누르면 열리는 장비 상태 (보기 전용)
Rectangle {
    id: ds
    width: 800; height: 480; color: Theme.bg
    property var store
    signal close()

    function rows(r) {
        var out = [{ok: store.online && r.online, t: store.online && r.online ? "연결됨" : "연결 끊김"}]
        if (r.online) {
            if (r.ready) out.push({ok: true, t: "준비 완료"})
            else {
                var parts = (r.reason || "준비 안 됨").split(" · ")
                for (var i = 0; i < parts.length && i < 3; i++) out.push({ok: false, t: parts[i]})
            }
        }
        if (r.mode) out.push({ok: true, t: r.mode === "hardware" ? "실제 장비" : "모의 장비", plain: true})
        return out
    }

    Text { x: 16; y: 12; height: 30; verticalAlignment: Text.AlignVCenter; text: "장비 상태"; color: Theme.ink; font.pixelSize: 18; font.weight: Font.Medium }
    Rectangle {
        x: 696; y: 10; width: 88; height: 34; radius: 17; color: Theme.panel; border.color: Theme.border
        Text { anchors.centerIn: parent; text: "닫기"; color: Theme.sub; font.pixelSize: 14 }
        TapHandler { onTapped: ds.close() }
    }

    Repeater {
        model: [{t: "공급 AGV", r: ds.store.supplier}, {t: "쌓기 AGV", r: ds.store.collector}]
        Rectangle {
            x: 16 + index * 260; y: 56; width: 248; height: 408; radius: 18; color: Theme.panel; border.color: Theme.border
            Text { x: 20; y: 20; text: modelData.t; color: Theme.ink; font.pixelSize: 17; font.weight: Font.Medium }
            Column {
                x: 20; y: 64; spacing: 14; width: 208
                Repeater {
                    model: ds.rows(modelData.r)
                    Row {
                        spacing: 10; width: 208
                        Rectangle {
                            width: 20; height: 20; radius: 10; visible: !modelData.plain
                            color: modelData.ok ? Theme.okBg : Theme.warnBg
                            Text { anchors.centerIn: parent; text: modelData.ok ? "✓" : "!"; color: modelData.ok ? Theme.ok : Theme.warn; font.pixelSize: 12; font.weight: Font.Bold }
                        }
                        Text {
                            width: 178; wrapMode: Text.WordWrap; text: modelData.t; font.pixelSize: 14
                            color: modelData.plain ? Theme.muted : modelData.ok ? Theme.ink : Theme.warn
                        }
                    }
                }
            }
        }
    }

    Rectangle {
        x: 536; y: 56; width: 248; height: 408; radius: 18; color: Theme.panel; border.color: Theme.border
        Text { x: 20; y: 20; text: "공급 재고"; color: Theme.ink; font.pixelSize: 17; font.weight: Font.Medium }
        Repeater {
            model: Theme.colors
            Item {
                x: 20; y: 64 + index * 48; width: 208; height: 36
                Rectangle { y: 4; width: 12; height: 12; radius: 6; color: Theme.blockColor(modelData) }
                Text { x: 20; text: Theme.name(modelData); color: Theme.ink; font.pixelSize: 14 }
                Text { x: 208 - width; text: ds.store.stock[modelData]; color: Theme.ink; font.pixelSize: 14; font.features: {"tnum": 1} }
                Rectangle { y: 26; width: 208; height: 8; radius: 4; color: Theme.line }
                Rectangle { y: 26; height: 8; radius: 4; color: Theme.blockColor(modelData); width: Math.min(208, 208 * ds.store.stock[modelData] / 6) }
            }
        }
        Rectangle { x: 20; y: 222; width: 208; height: 1; color: Theme.line }
        Text { x: 20; y: 240; text: "인계 칸"; color: Theme.ink; font.pixelSize: 17; font.weight: Font.Medium }
        Text {
            x: 20; y: 274; width: 208; wrapMode: Text.WordWrap; color: Theme.sub; font.pixelSize: 14
            text: {
                var z = ds.store.st && ds.store.st.zone ? ds.store.st.zone : {}
                var who = z.owner === "supplier" ? "공급 AGV 사용 중" : z.owner === "collector" ? "쌓기 AGV 사용 중" : "비어 있음"
                return who + (ds.store.handoffColor ? " · " + Theme.name(ds.store.handoffColor) + " 1개" : "")
            }
        }
        Text { x: 20; y: 320; text: "놓는 칸: " + Theme.name(String(ds.store.st ? ds.store.st.destination : "").replace("handoff-", "")); color: Theme.muted; font.pixelSize: 13 }
        Text { x: 20; y: 370; width: 208; wrapMode: Text.WordWrap; text: "재고 수정·출발 칸 적용은 젯봇 화면에서"; color: Theme.muted; font.pixelSize: 12 }
    }
}
