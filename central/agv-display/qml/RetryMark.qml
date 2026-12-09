import QtQuick
import QtQuick.Shapes

// 12/09: 다시 시도 표시. 바탕 없이 굵은 회전 화살표 (Lucide rotate-cw 모양, 24 단위 경로를 크기에 맞춤)
Item {
    id: rm
    property real size: 14
    property color tone: Theme.alert
    width: size; height: size
    Item {
        width: 24; height: 24; anchors.centerIn: parent; scale: rm.size / 24
        Shape {
            anchors.fill: parent
            preferredRendererType: Shape.CurveRenderer
            ShapePath {
                strokeColor: rm.tone; fillColor: "transparent"; strokeWidth: 2.8
                capStyle: ShapePath.RoundCap; joinStyle: ShapePath.RoundJoin
                PathSvg { path: "M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8 M21 3v5h-5" }
            }
        }
    }
}
