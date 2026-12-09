import QtQuick

// 12/09: NEXT 판 - 쌓일 순서대로 블록만 (첫 블록은 크게). 다시 시도할 블록에는 회전 화살표
Rectangle {
    id: np
    property var store
    readonly property var items: store ? store.nextQueue.slice(0, 4) : []
    width: 282; height: 101; radius: 18; color: Theme.panel; border.color: Theme.border
    Text { x: 20; y: 20; text: "NEXT"; color: Theme.sub; font.pixelSize: 13; font.weight: Font.Medium }
    Row {
        anchors.horizontalCenter: parent.horizontalCenter; anchors.bottom: parent.bottom; anchors.bottomMargin: 11
        spacing: np.items.length > 3 ? 20 : 28
        Repeater {
            model: np.items
            Item {
                width: cu.width; height: 50
                Block { id: cu; s: index === 0 ? 25 : 19; col: modelData.color; anchors.bottom: parent.bottom; opacity: index === 0 ? 1 : 0.9 }
                RetryMark { visible: !!modelData.retry; size: 14; x: cu.width - 4; y: parent.height - cu.height - 11 }
            }
        }
    }
}
