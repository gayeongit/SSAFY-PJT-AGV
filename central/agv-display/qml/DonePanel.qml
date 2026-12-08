import QtQuick

Item {
    id: dp
    width: 282; height: 416
    property var store
    signal again()
    readonly property var res: store.lastResult

    Text { x: 20; y: 22; text: "완료"; color: Theme.ok; font.pixelSize: 52; font.weight: Font.Medium }
    Text {
        x: 20; y: 92; color: Theme.ink; font.pixelSize: 18
        text: dp.res ? "블록 " + dp.res.blocks + "개 · " + dp.store.minsec(dp.res.seconds) : ""
    }
    Column {
        x: 20; y: 136; spacing: 12
        Repeater {
            model: [["멈춤", dp.store.pauseCount + "회"], ["끝난 시각", dp.res ? dp.res.endedAt : ""]]
            Item {
                width: 242; height: 18
                Text { text: modelData[0]; color: Theme.muted; font.pixelSize: 14 }
                Text { x: 242 - width; text: modelData[1]; color: Theme.ink; font.pixelSize: 14; font.features: {"tnum": 1} }
            }
        }
    }
    Rectangle {
        x: 20; y: 214; width: 242; height: 64; radius: 12; color: Theme.warnBg; border.color: Theme.warnLine
        visible: (dp.store.supplier.reason || "").indexOf("출발") >= 0
        Column {
            x: 16; anchors.verticalCenter: parent.verticalCenter; spacing: 4
            Text { text: "다음 작업 전에"; color: Theme.warn; font.pixelSize: 12 }
            Text { text: "젯봇에서 출발 칸 적용"; color: Theme.warn; font.pixelSize: 15 }
        }
    }
    Rectangle {
        x: 20; y: 340; width: 242; height: 56; radius: 28; color: Theme.ink
        Text { anchors.centerIn: parent; text: "새 작업"; color: "#FFFFFF"; font.pixelSize: 18; font.weight: Font.Medium }
        TapHandler { onTapped: dp.again() }
    }
}
