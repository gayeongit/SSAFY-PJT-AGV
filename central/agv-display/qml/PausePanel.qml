import QtQuick

// 멈춤: 누가, 왜, 할 일.
// 12/10: 할 일은 서버가 알려주는 '재개를 막는 것'(blockers)으로 만든다. 막는 게 남아 있으면 재개 버튼은 누를 수 없음.
// 공급 AGV 실패면 젯봇에서 이어서 시작하면 자동 재개. 젯봇은 다시 움직이는데 서버가 못 따라가면 그 상태를 보여준다.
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
        r = r.split("\n")[0]
        var dot = r.indexOf(". ")
        if (dot > 0) r = r.slice(0, dot + 1)
        return r === "운영자 정지" ? "화면에서 정지했어요" : r
    }
    readonly property var blockers: store.blockers || []
    // 젯봇 실패로 멈춘 상태 (젯봇 화면에서 이어서 시작해야 함)
    readonly property bool jetbotStopped: {
        var b = blockers
        for (var i = 0; i < b.length; i++)
            if (b[i].code === "not_ready" && b[i].text.indexOf("공급") === 0 && b[i].text.indexOf("준비 미완료") >= 0) return true
        return false
    }
    // 젯봇은 이어서 시작해서 움직이는데, 서버 재개가 막혀 있음
    readonly property bool jetbotMoving: who === "supplier" && store.supplier.ready && blockers.length > 0 && !jetbotStopped
    function shortFix(b) {
        switch (b.code) {
        case "stock_unknown": return "젯봇 칸별 재고 '확인 완료'"
        case "stock_shortage": return "젯봇 화면에서 재고 보충"
        case "zone_review": return "인계 칸 현장 확인"
        case "zone_busy": return "인계 칸 비우기 (사용 중인 로봇 끝내기)"
        case "carrying": return b.fix
        case "busy": return "다른 작업 끝내거나 종료"
        }
        if (b.code === "not_ready" && b.text.indexOf("공급") === 0 && b.text.indexOf("준비 미완료") >= 0) return ""
        return b.fix || b.text
    }
    readonly property var todo: {
        var out = []
        if (who === "supplier" && (jetbotStopped || !blockers.length)) out.push("젯봇과 블록 위치 확인")
        for (var i = 0; i < blockers.length; i++) {
            var f = shortFix(blockers[i])
            if (f && out.indexOf(f) < 0) out.push(f)
        }
        if (who === "supplier" && (jetbotStopped || !blockers.length)) out.push("젯봇 화면에서 이어서 시작")
        if (!out.length) out.push(who === "collector" ? "쌓기 AGV와 블록 상태 확인 후 재개" : "확인 후 재개")
        return out.slice(0, 3)
    }
    readonly property bool canResume: blockers.length === 0

    Text { x: 20; y: 22; text: "작업 멈춤"; color: Theme.bad; font.pixelSize: 22; font.weight: Font.Medium }
    Text {
        x: 262 - width; y: 28; color: Theme.muted; font.pixelSize: 13
        text: pa.who === "supplier" ? "공급 AGV" : pa.who === "collector" ? "쌓기 AGV" : pa.who === "operator" ? "운영자" : ""
    }
    // 사유 -> 할 일 -> 안내: 같은 간격으로 위에서부터
    Column {
        x: 20; y: 66; width: 242; spacing: 16
        Text {
            width: 242; wrapMode: Text.WordWrap; maximumLineCount: 3; elide: Text.ElideRight
            text: pa.reason; color: Theme.ink; font.pixelSize: 16; lineHeight: 1.2
        }
        Rectangle {
            width: 242; height: todoCol.y + todoCol.height + 12; radius: 12; color: Theme.chip
            Text { x: 16; y: 12; text: "할 일"; color: Theme.muted; font.pixelSize: 12 }
            Column {
                id: todoCol
                x: 16; y: 32; spacing: 6; width: 214
                Repeater {
                    model: pa.todo
                    Text { width: 214; wrapMode: Text.WordWrap; maximumLineCount: 2; elide: Text.ElideRight
                           text: (index + 1) + "  " + modelData; color: Theme.ink; font.pixelSize: 14 }
                }
            }
        }
    }
    // 버튼 바로 위 한 줄: 거절 이유 > 젯봇은 움직이는 중 > 자동 재개 안내
    Text {
        x: 20; y: 310; width: 242; wrapMode: Text.WordWrap; maximumLineCount: 2; elide: Text.ElideRight
        font.pixelSize: 13
        color: pa.store.alert ? Theme.alert : pa.jetbotMoving ? Theme.alert : Theme.ok
        text: pa.store.alert ? pa.store.alert
            : pa.jetbotMoving ? "젯봇은 다시 움직이는 중이에요. 할 일을 마치면 자동으로 재개돼요"
            : pa.who === "supplier" ? "젯봇에서 이어서 시작하면 여기도 자동으로 재개돼요" : ""
    }
    Rectangle {
        x: 20; y: 348; width: 114; height: 48; radius: 24
        color: pa.confirmEnd ? Theme.badBg : Theme.panel; border.color: pa.confirmEnd ? Theme.bad : Theme.trackDash
        Text { anchors.centerIn: parent; text: pa.confirmEnd ? "한 번 더" : "작업 종료"; color: pa.confirmEnd ? Theme.bad : Theme.sub; font.pixelSize: 15 }
        TapHandler { onTapped: { if (pa.confirmEnd) pa.end(); pa.confirmEnd = !pa.confirmEnd } }
        Timer { running: pa.confirmEnd; interval: 3000; onTriggered: pa.confirmEnd = false }
    }
    Rectangle {   // 막는 게 남아 있으면 누를 수 없음 (할 일에 이유가 있음)
        x: 146; y: 348; width: 116; height: 48; radius: 24
        color: pa.canResume ? Theme.ink : Theme.chip
        Text { anchors.centerIn: parent; text: "재개"; color: pa.canResume ? "#FFFFFF" : Theme.faint; font.pixelSize: 16; font.weight: Font.Medium }
        TapHandler { enabled: pa.canResume; onTapped: pa.resume() }
    }
}
