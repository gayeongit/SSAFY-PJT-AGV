import QtQuick

// 12/10: 그 로봇 때문에 작업이 멈췄을 때, 로봇 둘레에서 빨간 원 세 개가 차례로 커지며 사라진다 (2.4초마다)
Item {
    id: ar
    property real size: 30      // 로봇 크기
    property real round: 15     // 로봇 모서리 (원이면 size/2)
    property bool running: false
    width: size; height: size
    visible: running
    Repeater {
        model: 3
        Rectangle {
            anchors.centerIn: parent; width: ar.size; height: ar.size; radius: ar.round
            color: "transparent"; border.color: Theme.bad; border.width: 2
            opacity: 0
            SequentialAnimation on scale {
                running: ar.running; loops: Animation.Infinite
                PauseAnimation { duration: index * 533 }
                NumberAnimation { from: 1; to: 2.3; duration: 1600; easing.type: Easing.OutCubic }
                PauseAnimation { duration: (2 - index) * 533 }
            }
            SequentialAnimation on opacity {
                running: ar.running; loops: Animation.Infinite
                PauseAnimation { duration: index * 533 }
                NumberAnimation { from: 0.6; to: 0; duration: 1600; easing.type: Easing.OutCubic }
                PauseAnimation { duration: (2 - index) * 533 }
            }
        }
    }
}
