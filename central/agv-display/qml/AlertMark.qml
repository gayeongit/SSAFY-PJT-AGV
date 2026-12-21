import QtQuick
import QtQuick.Shapes

// 12/09: 확인 필요 표시. 다시 시도 표시와 같은 굵은 선 아이콘 + 같은 색 글씨, 바탕 없음
Row {
    id: am
    property string text: "확인 필요"
    property color tone: Theme.alert
    spacing: 3; height: 18
    Item {
        width: 12; height: 12; anchors.verticalCenter: parent.verticalCenter
        Item {
            width: 24; height: 24; anchors.centerIn: parent; scale: 12 / 24
            Shape {
                anchors.fill: parent
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: am.tone; fillColor: "transparent"; strokeWidth: 2.8; capStyle: ShapePath.RoundCap
                    PathSvg { path: "M12 2a10 10 0 1 0 0.001 0 M12 8v4 M12 16h.01" }
                }
            }
        }
    }
    Text { text: am.text; color: am.tone; font.pixelSize: 11; font.weight: Font.DemiBold; anchors.verticalCenter: parent.verticalCenter }
}
