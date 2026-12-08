import QtQuick

// 멈춤: 누가, 왜, 할 일. 공급 AGV 실패면 젯봇에서 이어서 시작하면 자동 재개.
Item {
    id: pa
    width: 282; height: 416
    property var store
    signal resume()
    signal end()
    property bool confirmEnd: false
    onVisibleChanged: confirmEnd = false

    readonly property string who: store.pauseWho
    readonly property string reason: {
        var r = store.job ? store.job.reason : ""
        var i = r.indexOf("젯봇: ")
        if (i >= 0) r = r.slice(i + 4)
        r = r.replace(/^공급 AGV( 준비 해제)? · /, "").replace(/^수거·적재 AGV · /, "").replace(/ · 확인 후 재개$/, "").replace(/ · 현장 확인 후 재개$/, "")
        var dot = r.indexOf(". ")
        if (dot > 0) r = r.slice(0, dot + 1)
        return r === "운영자 정지" ? "화면에서 정지했어요" : r
    }
    readonly property var todo: who === "supplier" ? ["젯봇과 블록 위치 확인", "젯봇 화면에서 이어서 시작"]
                              : who === "collector" ? ["쌓기 AGV와 블록 상태 확인", "준비되면 재개"]
                              : ["확인 후 재개"]

    Text { x: 20; y: 22; text: "작업 멈춤"; color: Theme.bad; font.pixelSize: 22; font.weight: Font.Medium }
    Text {
        x: 262 - width; y: 28; color: Theme.muted; font.pixelSize: 13
        text: pa.who === "supplier" ? "공급 AGV" : pa.who === "collector" ? "쌓기 AGV" : pa.who === "operator" ? "운영자" : ""
    }
    // 사유 -> 할 일 -> 안내: 같은 간격으로 위에서부터
    Column {
        x: 20; y: 66; width: 242; spacing: 20
        Text {
            width: 242; wrapMode: Text.WordWrap; maximumLineCount: 4; elide: Text.ElideRight
            text: pa.reason; color: Theme.ink; font.pixelSize: 16; lineHeight: 1.25
        }
        Rectangle {
            width: 242; height: todoCol.y + todoCol.height + 14; radius: 12; color: Theme.chip
            Text { x: 16; y: 12; text: "할 일"; color: Theme.muted; font.pixelSize: 12 }
            Column {
                id: todoCol
                x: 16; y: 34; spacing: 8
                Repeater { model: pa.todo; Text { text: (index + 1) + "  " + modelData; color: Theme.ink; font.pixelSize: 14 } }
            }
        }
        Text {
            width: 242; wrapMode: Text.WordWrap; visible: pa.who === "supplier"
            text: "젯봇에서 이어서 시작하면 여기도 자동으로 재개돼요"; color: Theme.ok; font.pixelSize: 13
        }
    }
    Rectangle {
        x: 20; y: 348; width: 114; height: 48; radius: 24
        color: pa.confirmEnd ? Theme.badBg : Theme.panel; border.color: pa.confirmEnd ? Theme.bad : Theme.trackDash
        Text { anchors.centerIn: parent; text: pa.confirmEnd ? "한 번 더" : "작업 종료"; color: pa.confirmEnd ? Theme.bad : Theme.sub; font.pixelSize: 15 }
        TapHandler { onTapped: { if (pa.confirmEnd) pa.end(); pa.confirmEnd = !pa.confirmEnd } }
        Timer { running: pa.confirmEnd; interval: 3000; onTriggered: pa.confirmEnd = false }
    }
    Rectangle {
        x: 146; y: 348; width: 116; height: 48; radius: 24; color: Theme.ink
        Text { anchors.centerIn: parent; text: "재개"; color: "#FFFFFF"; font.pixelSize: 16; font.weight: Font.Medium }
        TapHandler { onTapped: pa.resume() }
    }
}
