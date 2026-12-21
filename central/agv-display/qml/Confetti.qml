import QtQuick

Item {
    id: cf
    property bool running: false
    clip: true
    Repeater {
        model: 26
        Rectangle {
            id: p
            readonly property var cols: ["#E5534B", "#4A8FE7", "#3FB27F", "#E9B949", "#8E6BD8"]
            width: 9; height: 5; radius: 1
            color: cols[index % 5]
            x: 20 + (index * 97) % (cf.width - 40)
            y: -20
            opacity: 0
            SequentialAnimation {
                running: cf.running; loops: Animation.Infinite
                PauseAnimation { duration: (index * 173) % 1600 }
                ParallelAnimation {
                    NumberAnimation { target: p; property: "y"; from: -10; to: cf.height + 10; duration: 2600 + (index * 61) % 900; easing.type: Easing.InQuad }
                    NumberAnimation { target: p; property: "rotation"; from: 0; to: 260 + index * 13; duration: 2600 }
                    SequentialAnimation {
                        NumberAnimation { target: p; property: "opacity"; to: 1; duration: 150 }
                        PauseAnimation { duration: 2000 }
                        NumberAnimation { target: p; property: "opacity"; to: 0; duration: 400 }
                    }
                }
            }
        }
    }
}
