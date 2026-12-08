import QtQuick
import "logo_faces.js" as Faces

// 대기 화면 로고: 블록으로 쌓은 AGV.
// 차체가 아래층부터 한 줄씩 채워지고 -> 그리퍼가 벌어진 채 나타나고 -> 라임 블록이 내려앉고 -> 그리퍼가 오므려 잡는다.
// 면 목록은 tools/make_logo_faces.py 로 만든 logo_faces.js. 차체 Canvas 는 지우지 않고 새 줄만 덧그린다.
Item {
    id: logo
    property bool running: true
    property real k: 0.92                 // 크기
    property int rowMs: 32                // 차체 한 줄 간격
    readonly property var data_: Faces.LOGO
    width: data_.w * k + 2
    height: data_.h * k + 2

    function paintFaces(ctx, fs) {
        for (var i = 0; i < fs.length; i++) {
            var f = fs[i]
            ctx.beginPath(); ctx.moveTo(f[0], f[1])
            for (var j = 2; j < 8; j += 2) ctx.lineTo(f[j], f[j + 1])
            ctx.closePath()
            ctx.fillStyle = f[8]; ctx.fill()
            ctx.lineWidth = 1; ctx.strokeStyle = f[9]; ctx.stroke()
        }
    }

    Item {
        id: art
        anchors.fill: parent

        Canvas {
            id: body
            anchors.fill: parent
            property int shown: 0
            property int painted: 0
            property bool clear: true
            onShownChanged: requestPaint()
            onPaint: {
                var ctx = getContext("2d")
                if (clear) { ctx.reset(); painted = 0; clear = false }
                ctx.save(); ctx.translate(1, 1); ctx.scale(logo.k, logo.k)
                for (var r = painted; r < shown && r < logo.data_.rows.length; r++) logo.paintFaces(ctx, logo.data_.rows[r])
                ctx.restore()
                painted = Math.min(shown, logo.data_.rows.length)
            }
            Timer {
                id: rows
                interval: logo.rowMs; repeat: true
                onTriggered: { body.shown++; if (body.shown >= logo.data_.rows.length) stop() }
            }
        }

        // 그리퍼 두 집게: 벌어진 채 나타났다가 블록이 앉으면 오므린다
        property real open: 2.6
        Canvas {
            id: jawL
            anchors.fill: parent; opacity: 0
            x: -logo.data_.jawDX * logo.k * art.open; y: -logo.data_.jawDY * logo.k * art.open
            onPaint: { var c = getContext("2d"); c.reset(); c.translate(1, 1); c.scale(logo.k, logo.k); logo.paintFaces(c, logo.data_.jawL) }
        }
        Canvas {
            id: cargo
            anchors.fill: parent; opacity: 0
            onPaint: { var c = getContext("2d"); c.reset(); c.translate(1, 1); c.scale(logo.k, logo.k); logo.paintFaces(c, logo.data_.cargo) }
            transform: Translate { id: drop; y: 0 }
        }
        Canvas {
            id: jawR
            anchors.fill: parent; opacity: 0
            x: logo.data_.jawDX * logo.k * art.open; y: logo.data_.jawDY * logo.k * art.open
            onPaint: { var c = getContext("2d"); c.reset(); c.translate(1, 1); c.scale(logo.k, logo.k); logo.paintFaces(c, logo.data_.jawR) }
        }
    }

    SequentialAnimation {
        running: logo.running; loops: Animation.Infinite
        ScriptAction { script: {
            art.opacity = 1; body.clear = true; body.shown = 0; body.requestPaint()
            jawL.opacity = 0; jawR.opacity = 0; art.open = 2.6; cargo.opacity = 0; drop.y = -70
            rows.restart()
        } }
        PauseAnimation { duration: logo.data_.rows.length * logo.rowMs + 150 }
        NumberAnimation { targets: [jawL, jawR]; property: "opacity"; to: 1; duration: 220 }
        ParallelAnimation {
            NumberAnimation { target: cargo; property: "opacity"; to: 1; duration: 150 }
            NumberAnimation { target: drop; property: "y"; to: 0; duration: 650; easing.type: Easing.OutBounce }
        }
        PauseAnimation { duration: 120 }
        NumberAnimation { target: art; property: "open"; to: 0; duration: 380; easing.type: Easing.OutBack }
        PauseAnimation { duration: 4200 }
        NumberAnimation { target: art; property: "opacity"; to: 0; duration: 500 }
        PauseAnimation { duration: 400 }
    }
}
