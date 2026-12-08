import QtQuick

// 대기 화면: 터치가 한동안 없으면 뜨고, 누르면 사라진다
// 그림(240) + 제목 + 설명을 한 덩어리로 화면 가운데에, "화면을 누르면 시작"은 아래에 따로.
Rectangle {
    id: idle
    width: 800; height: 480; color: Theme.bg
    property var store
    property var cells: []
    readonly property bool hasResult: store.lastResult !== null

    Column {
        id: group
        anchors.horizontalCenter: parent.horizontalCenter
        y: (idle.height - height) / 2 - 14
        spacing: 0

        // 완료한 작업이 있으면 그 모양(그려진 블록 범위를 가운데에), 없으면 팀 로고
        Item {
            id: art
            // 높이 = 실제 그림 높이 -> 그림·제목 간격이 늘 같고, 덩어리 전체가 가운데
            width: 320; height: idle.hasResult ? tw.box.height : logoArt.height
            anchors.horizontalCenter: parent.horizontalCenter
            property real bob: 0
            SequentialAnimation on bob {
                running: idle.visible && idle.hasResult; loops: Animation.Infinite
                NumberAnimation { to: -7; duration: 2200; easing.type: Easing.InOutSine }
                NumberAnimation { to: 7; duration: 2200; easing.type: Easing.InOutSine }
            }
            Tower {
                id: tw
                visible: idle.hasResult
                s: 46; cells: idle.cells; showFloor: false
                x: art.width / 2 - (box.x + box.width / 2)
                y: art.height / 2 - (box.y + box.height / 2) + art.bob
            }
            LogoBlocks {
                id: logoArt
                visible: !idle.hasResult
                running: visible && idle.visible
                k: 0.8
                anchors.centerIn: parent
            }
        }
        Item { width: 1; height: 30 }
        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            text: "테트리스"; color: Theme.ink; font.pixelSize: 30; font.weight: Font.Medium
        }
        Item { width: 1; height: 8 }
        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            color: Theme.sub; font.pixelSize: 15
            text: idle.hasResult ? "직전 작업 · 블록 " + idle.store.lastResult.blocks + "개 · " + idle.store.minsec(idle.store.lastResult.seconds) + " · " + idle.store.lastResult.endedAt
                                 : "공급 AGV · 쌓기 AGV · 라즈베리파이 관제"
        }
    }
    Text {
        anchors.horizontalCenter: parent.horizontalCenter; y: 438
        text: "화면을 누르면 시작"; color: Theme.muted; font.pixelSize: 14
        SequentialAnimation on opacity { running: idle.visible; loops: Animation.Infinite
            NumberAnimation { to: 0.3; duration: 1100 } NumberAnimation { to: 1; duration: 1100 } }
    }
}
