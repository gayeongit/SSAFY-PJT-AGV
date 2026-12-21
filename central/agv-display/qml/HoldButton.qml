import QtQuick

// 길게 눌러야 동작하는 버튼 (누르는 동안 채워짐)
Rectangle {
    id: hb
    property string label: "길게 눌러 정지"
    property int holdMs: 1000
    property color tone: Theme.bad
    property bool solid: false          // 채운 버튼 (시작)
    property bool ready: true
    signal activated()
    width: 242; height: 48; radius: 24
    color: solid ? (ready ? tone : Theme.line) : Theme.panel
    border.color: solid ? "transparent" : tone; border.width: 1.5
    clip: true
    property real fill: 0
    Rectangle { x: 0; y: 0; height: parent.height; width: parent.width * hb.fill; radius: hb.radius; color: hb.solid ? Qt.alpha("#FFFFFF", 0.22) : Qt.alpha(hb.tone, 0.18) }
    Text { anchors.centerIn: parent; text: hb.label; color: hb.solid ? (hb.ready ? "#FFFFFF" : Theme.muted) : hb.tone; font.pixelSize: hb.solid ? 18 : 15; font.weight: Font.Medium }
    NumberAnimation on fill { id: grow; running: false; to: 1; duration: hb.holdMs
        onFinished: { if (hb.fill >= 1) hb.activated(); hb.fill = 0 } }
    TapHandler {
        enabled: hb.ready
        onPressedChanged: {
            if (pressed) { hb.fill = 0; grow.restart() }
            else { grow.stop(); hb.fill = 0 }
        }
    }
}
