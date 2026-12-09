import QtQuick

Item {
    id: bar
    width: 800; height: 44
    property var store
    signal openDevices()

    function dotColor(r, who) {
        if (!store.online || !r.online) return Theme.bad
        if (store.pauseWho === who) return Theme.bad
        return r.ready ? Theme.ok : "#E0A030"
    }

    Row {
        x: 16; y: 8; spacing: 8
        Repeater {
            model: [{who: "supplier", label: "공급 AGV"}, {who: "collector", label: "쌓기 AGV"}]
            Rectangle {
                height: 30; radius: 15; color: Theme.panel; border.color: Theme.border
                width: rowIn.implicitWidth + 26
                Row {
                    id: rowIn; anchors.centerIn: parent; spacing: 7
                    Rectangle {
                        anchors.verticalCenter: parent.verticalCenter; width: 9; height: 9; radius: 4.5
                        color: bar.dotColor(modelData.who === "supplier" ? bar.store.supplier : bar.store.collector, modelData.who)
                    }
                    Text { text: modelData.label; color: Theme.ink; font.pixelSize: 14 }
                }
                TapHandler { onTapped: bar.openDevices() }
            }
        }
    }
    Row {
        anchors.right: parent.right; anchors.rightMargin: 16; y: 8; spacing: 10
        Rectangle {
            visible: bar.store.mode === "demo"; height: 30; width: 52; radius: 15; color: Theme.warnBg
            Text { anchors.centerIn: parent; text: "데모"; color: Theme.warn; font.pixelSize: 13 }
        }
        Rectangle {
            visible: !bar.store.online; height: 30; width: offText.implicitWidth + 28; radius: 15; color: Theme.badBg
            Text { id: offText; anchors.centerIn: parent; text: bar.store.offlineReason || "서버 연결 끊김"; color: Theme.bad; font.pixelSize: 13 }
        }
        Text {
            id: clock; height: 30; verticalAlignment: Text.AlignVCenter
            color: Theme.sub; font.pixelSize: 15; font.features: {"tnum": 1}
            text: Qt.formatTime(new Date(), "HH:mm")
            Timer { interval: 5000; running: true; repeat: true; onTriggered: clock.text = Qt.formatTime(new Date(), "HH:mm") }
        }
    }
}
