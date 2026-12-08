import QtQuick
import QtQuick.Shapes

// 색 고르기 버튼과 같은 크기의 동그라미 아이콘 버튼 (이모지 글꼴 없이 24칸 격자에 직접 그림)
// 매끄러운 선은 run.py 의 4x 멀티샘플링(MSAA)으로 처리
Item {
    id: ib
    property string icon: "broom"     // broom | undo
    signal clicked()
    width: 52; height: 52
    opacity: enabled ? 1 : 0.35

    Rectangle {
        anchors.centerIn: parent; width: 40; height: 40; radius: 20
        color: tap.pressed ? Theme.line : Theme.chip; border.color: Theme.trackDash
    }
    Shape {
        anchors.centerIn: parent; width: 24; height: 24
        visible: ib.icon === "broom"
        rotation: 30
        ShapePath {   // 손잡이 + 묶음
            strokeColor: Theme.ink; strokeWidth: 1.8; fillColor: "transparent"
            joinStyle: ShapePath.RoundJoin; capStyle: ShapePath.RoundCap
            PathSvg { path: "M12 1.5 V8.5 M8.5 8.5 H15.5 A1.5 1.5 0 0 1 17 10 V12 H7 V10 A1.5 1.5 0 0 1 8.5 8.5 Z" }
        }
        ShapePath {   // 솔
            strokeColor: Theme.ink; strokeWidth: 1.8; fillColor: "transparent"
            joinStyle: ShapePath.RoundJoin; capStyle: ShapePath.RoundCap
            PathSvg { path: "M7 12 L5.6 20.2 A1 1 0 0 0 6.6 21.4 H17.4 A1 1 0 0 0 18.4 20.2 L17 12 M10 16.5 V21.4 M14 16.5 V21.4" }
        }
    }
    Shape {
        anchors.centerIn: parent; width: 24; height: 24
        visible: ib.icon === "undo"
        ShapePath {
            strokeColor: Theme.ink; strokeWidth: 1.8; fillColor: "transparent"
            joinStyle: ShapePath.RoundJoin; capStyle: ShapePath.RoundCap
            PathSvg { path: "M9 14.5 L4 9.5 L9 4.5 M4 9.5 H14.5 A5.5 5.5 0 0 1 14.5 20.5 H11" }
        }
    }
    TapHandler { id: tap; enabled: ib.enabled; onTapped: ib.clicked() }
}
