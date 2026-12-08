import QtQuick
import QtQuick.Shapes
import QtCore

// 위에서 본 트랙: 칸 6개, 놓는 칸 바깥쪽 일직선 위에 인계 칸, 적재 구역, 로봇 2대
// 놓는 칸은 서버 destination 을 따라간다 ("orange" / "handoff-orange", 없으면 주황).
// 모든 칸은 트랙 선에서 같은 간격(gap)만큼 떨어져 있다.
Item {
    id: m
    width: 470; height: 416
    property var store

    // ---------- 치수 ----------
    readonly property real trackW: 18
    readonly property real cell: 26          // 색 칸
    readonly property real hand: 40          // 인계 칸
    readonly property real gap: 12           // 트랙 선 ~ 칸, 칸 ~ 인계 칸 간격
    readonly property real off: trackW / 2 + gap + cell / 2          // 트랙 중심선 ~ 색 칸 중심
    readonly property real hoff: off + cell / 2 + gap + hand / 2     // 트랙 중심선 ~ 인계 칸 중심
    readonly property real rc: 48            // 모서리 반지름
    readonly property real xl: 110
    readonly property real xr: 360
    readonly property real yt: dropSide === "bottom" ? 93 : 118       // 인계 칸이 아래쪽이면 트랙을 올린다
    readonly property real yb: yt + 218

    // 실제 트랙 순서와 같은 배치: 위 주황 · 오른쪽 노랑 · 아래 빨강·파랑 · 왼쪽 보라·초록 (f: 그 변에서의 위치)
    readonly property var stations: [
        {n: "orange", side: "top", f: 0.5}, {n: "yellow", side: "right", f: 0.5},
        {n: "red", side: "bottom", f: 0.75}, {n: "blue", side: "bottom", f: 0.25},
        {n: "purple", side: "left", f: 0.75}, {n: "green", side: "left", f: 0.25}
    ]
    function station(n) { for (var i = 0; i < stations.length; i++) if (stations[i].n === n) return stations[i]; return stations[0] }

    readonly property string drop: {
        var d = store.st && store.st.destination ? String(store.st.destination).replace(/^handoff-/, "") : ""
        return Theme.station[d] ? d : "orange"
    }
    readonly property string dropSide: station(drop).side
    readonly property bool dropHoriz: dropSide === "top" || dropSide === "bottom"
    // 놓는 칸·인계 칸 이름은 옆 칸과 먼 쪽(변의 끝 쪽)에, 쌓기 AGV는 그 반대쪽에
    readonly property int labelDir: station(drop).f > 0.5 ? 1 : -1

    // 변 위 위치 -> 트랙 중심선 위 점, 바깥쪽 방향, 진행 방향
    function onTrack(st) {
        // f: 변 전체 길이 기준 (실제 맵처럼 빨강·파랑, 초록·보라가 변의 1/4, 3/4 자리)
        if (st.side === "top" || st.side === "bottom") return Qt.point(xl + st.f * (xr - xl), st.side === "top" ? yt : yb)
        return Qt.point(st.side === "left" ? xl : xr, yt + st.f * (yb - yt))
    }
    function outward(side) { return side === "top" ? Qt.point(0, -1) : side === "bottom" ? Qt.point(0, 1) : side === "left" ? Qt.point(-1, 0) : Qt.point(1, 0) }
    function along(side) { return side === "top" || side === "bottom" ? Qt.point(1, 0) : Qt.point(0, 1) }
    function center(st, d) { var p = onTrack(st), o = outward(st.side); return Qt.point(p.x + o.x * d, p.y + o.y * d) }

    readonly property point handC: center(station(drop), hoff)
    readonly property string trackPath: "M" + (xl + rc) + "," + yt + " H" + (xr - rc) + " A" + rc + "," + rc + " 0 0 1 " + xr + "," + (yt + rc)
        + " V" + (yb - rc) + " A" + rc + "," + rc + " 0 0 1 " + (xr - rc) + "," + yb + " H" + (xl + rc)
        + " A" + rc + "," + rc + " 0 0 1 " + xl + "," + (yb - rc) + " V" + (yt + rc) + " A" + rc + "," + rc + " 0 0 1 " + (xl + rc) + "," + yt + " Z"

    // 경로 시작(위 변 왼쪽 끝)에서 그 칸까지 길이 / 전체 길이
    function at(n) {
        var st = station(n), p = onTrack(st)
        var w = xr - xl - 2 * rc, h = yb - yt - 2 * rc, q = Math.PI * rc / 2, s
        if (st.side === "top") s = p.x - (xl + rc)
        else if (st.side === "right") s = w + q + (p.y - (yt + rc))
        else if (st.side === "bottom") s = w + 2 * q + h + ((xr - rc) - p.x)
        else s = 2 * w + h + 3 * q + ((yb - rc) - p.y)
        return s / (2 * w + 2 * h + 4 * q)
    }

    readonly property bool supAlarm: store.pauseWho === "supplier"
    readonly property bool colAlarm: store.pauseWho === "collector"
    // 공급 AGV가 못 찾은 칸: 젯봇 사유("한 바퀴 동안 초록 수거 실패")에 든 색
    readonly property string missed: {
        if (!supAlarm) return ""
        var r = store.supplier.reason || ""
        for (var i = 0; i < stations.length; i++) if (r.indexOf(Theme.name(stations[i].n)) >= 0) return stations[i].n
        return ""
    }

    // ---------- 공급 AGV 움직임 ----------
    // 서버는 칸에 "도착"했을 때만 현재 칸을 알려 준다(station_since). 그래서
    //  - 주행 단계(searching/transporting)면 출발 시각부터 다음 칸까지 예상 시간에 맞춰 트랙을 따라 미리 움직이고,
    //  - 다음 칸 바로 앞(약 93%)에서 도착 소식을 기다렸다가, 소식이 오면 마저 들어간다.
    //  - 칸 사이 시간은 실제 도착 시각으로 칸마다 배운다(처음엔 store.segDefault).
    readonly property var order: ["orange", "yellow", "red", "blue", "purple", "green"]    // 화면 시계 방향 = 경로 방향
    readonly property var movingPhases: ["searching", "transporting"]
    function nextOf(n, dir) { var i = order.indexOf(n); return order[(i + dir + order.length) % order.length] }
    function frac(v) { return v - Math.floor(v) }
    property var learned: ({})            // "orange>yellow": 초
    // 배운 시간은 앱 폴더 segment_times.ini 에 서버 주소별로 저장 (시뮬레이터·실제 장비가 안 섞임, 데모는 저장 안 함)
    // 파일을 지우면 다음 실행 때 처음부터 다시 배운다.
    Settings { id: saved; location: Qt.resolvedUrl("../segment_times.ini"); category: "track"; property string times: "{}" }
    function savedAll() { try { return JSON.parse(saved.times) || {} } catch (e) { return {} } }
    Component.onCompleted: if (store.mode === "live") learned = savedAll()[store.url] || {}
    property string _st: ""
    property real _dep: 0
    property bool _moving: false

    function target(now) {
        var sup = store.supplier, S = sup.station
        if (!Theme.station[S]) return at(drop)
        if (movingPhases.indexOf(sup.phase) < 0) return at(S)
        var dir = store.supplierDir, B = nextOf(S, dir)
        // 지나치던 칸이면 도착 = 출발, 칸에 서 있다가 움직이기 시작했으면 단계가 바뀐 때가 출발
        var dep = Math.max(sup.station_since || 0, sup.phase_since || 0)
        var D = learned[S + ">" + B] || store.segDefault
        var x = Math.max(0, now - dep) / D
        var f = x < 0.85 ? x : 0.85 + 0.08 * (1 - Math.exp(-(x - 0.85) / 0.12))
        var seg = frac(dir > 0 ? at(B) - at(S) : at(S) - at(B))
        return frac(at(S) + dir * f * seg)
    }
    function learn() {
        var sup = store.supplier, S = sup.station || ""
        if (S !== _st) {
            if (_moving && _dep > 0 && S === nextOf(_st, store.supplierDir) && sup.station_since) {
                var d = sup.station_since - _dep, k = _st + ">" + S
                if (d > 0.5 && d < 120) {
                    var L = learned; L[k] = Math.round((L[k] ? L[k] * 0.5 + d * 0.5 : d) * 100) / 100; learned = L
                    if (store.mode === "live") { var all = savedAll(); all[store.url] = L; saved.times = JSON.stringify(all); saved.sync() }
                }
            }
            _st = S
        }
        _moving = movingPhases.indexOf(sup.phase) >= 0
        _dep = Math.max(sup.station_since || 0, sup.phase_since || 0)
    }
    Connections { target: m.store; function onStChanged() { m.learn() } }

    property real track: at(drop)         // 화면에 그리는 위치(경로 비율). 목표를 부드럽게 따라간다
    property bool snapped: false
    onVisibleChanged: snapped = false
    Timer {
        interval: 33; repeat: true; running: m.visible
        onTriggered: {
            var t = m.target(m.store.serverNow())
            if (!m.snapped) { m.track = t; m.snapped = true; return }
            var diff = t - m.frac(m.track)
            diff -= Math.round(diff)                 // 가까운 쪽으로 (0.5 넘으면 반대로)
            m.track += Math.abs(diff) < 0.0003 ? diff : diff * 0.2
        }
    }

    Text { x: 20; y: 20; text: "트랙"; color: Theme.muted; font.pixelSize: 13 }

    Shape {
        anchors.fill: parent
        ShapePath {
            fillColor: "transparent"; strokeColor: Theme.track; strokeWidth: m.trackW
            PathSvg { path: m.trackPath }
        }
        ShapePath {
            fillColor: "transparent"; strokeColor: Theme.trackDash; strokeWidth: 1.5
            strokeStyle: ShapePath.DashLine; dashPattern: [4, 4]
            PathSvg { path: m.trackPath }
        }
    }

    // 색 칸
    Repeater {
        model: m.stations
        Item {
            readonly property point c: m.center(modelData, m.off)
            readonly property bool isDrop: modelData.n === m.drop
            x: c.x - m.cell / 2; y: c.y - m.cell / 2; width: m.cell; height: m.cell
            Rectangle { anchors.fill: parent; radius: 5; color: Theme.station[modelData.n] }
            Rectangle {   // 공급 AGV가 못 찾은 칸
                anchors.centerIn: parent; width: 36; height: 36; radius: 18; color: "transparent"
                border.color: Theme.bad; border.width: 2.5
                visible: m.missed === modelData.n
                SequentialAnimation on opacity { running: m.missed !== ""; loops: Animation.Infinite
                    NumberAnimation { to: 0.2; duration: 700 } NumberAnimation { to: 1; duration: 700 } }
            }
            // 이름: 바깥쪽. 놓는 칸은 바깥쪽에 인계 칸이 있으니 진행 방향 반대쪽 옆에
            Text {
                id: lab
                text: parent.isDrop && m.dropHoriz ? "놓는 칸 · " + Theme.name(modelData.n) : Theme.name(modelData.n)
                color: Theme.sub; font.pixelSize: 12
                // 놓는 칸: 위·아래 변이면 "놓는 칸 · 색"을 인계 칸 이름과 끝을 맞춰 옆에, 왼쪽·오른쪽 변이면 색 이름만 위나 아래에
                readonly property string side: !parent.isDrop ? modelData.side
                    : m.dropHoriz ? (m.labelDir > 0 ? "right" : "left") : (m.labelDir > 0 ? "bottom" : "top")
                readonly property real pad: parent.isDrop ? (m.hand - m.cell) / 2 : 0
                x: side === "left" ? -width - 8 - pad : side === "right" ? m.cell + 8 + pad : (m.cell - width) / 2
                y: side === "top" ? -height - 4 : side === "bottom" ? m.cell + 4 : (m.cell - height) / 2
            }
        }
    }

    // 인계 칸: 놓는 칸 바깥쪽 일직선 위
    Rectangle {
        x: m.handC.x - m.hand / 2; y: m.handC.y - m.hand / 2; width: m.hand; height: m.hand
        radius: 8; color: "transparent"; border.color: Theme.trackDash; border.width: 2
        Rectangle {
            anchors.centerIn: parent; width: 22; height: 22; radius: 4
            color: Theme.blockColor(m.store.handoffColor)
            scale: m.store.handoffColor ? 1 : 0
            Behavior on scale { NumberAnimation { duration: 350; easing.type: Easing.OutBack } }
        }
        Text {
            text: "인계 칸"; color: Theme.sub; font.pixelSize: 12
            x: !m.dropHoriz ? (m.hand - width) / 2 : m.labelDir > 0 ? m.hand + 8 : -width - 8
            y: m.dropHoriz ? (m.hand - height) / 2 : m.labelDir > 0 ? m.hand + 4 : -height - 4
        }
    }

    // 적재 구역 (쌓기 AGV가 쌓는 곳)
    Rectangle {
        x: 376; y: 20; width: 78; height: 50; radius: 10; color: Theme.chip; border.color: Theme.border
        Text { anchors.centerIn: parent; text: "적재 구역"; color: Theme.sub; font.pixelSize: 12 }
    }

    // 쌓기 AGV: 대기(적재 구역 아래) / 인계 칸 옆에서 가져가는 중 / 운반 중
    Item {
        id: colBot
        width: 28; height: 28
        readonly property point grab: { var a = m.along(m.dropSide), d = -m.labelDir * (m.hand / 2 + 10 + 14); return Qt.point(m.handC.x + a.x * d, m.handC.y + a.y * d) }
        readonly property point spot: m.store.collectorState === "collect" ? grab : Qt.point(415, 96)
        x: spot.x - 14; y: spot.y - 14
        Behavior on x { NumberAnimation { duration: 1200; easing.type: Easing.InOutCubic } }
        Behavior on y { NumberAnimation { duration: 1200; easing.type: Easing.InOutCubic } }
        Rectangle { anchors.centerIn: parent; width: 40; height: 40; radius: 20; color: "transparent"; border.color: Theme.bad; border.width: 2; visible: m.colAlarm }
        Rectangle { anchors.fill: parent; radius: 8; color: Theme.sub }
        Rectangle { anchors.centerIn: parent; width: 8; height: 8; radius: 4; color: m.colAlarm ? Theme.bad : "#FFFFFF" }
        Rectangle {
            x: 18; y: -8; width: 14; height: 14; radius: 3; border.color: "#FFFFFF"; border.width: 1.5
            color: Theme.blockColor(m.store.collectorCarry); visible: m.store.collectorCarry !== ""
        }
    }

    // 공급 AGV
    PathInterpolator {
        id: pi
        progress: m.track - Math.floor(m.track)
        path: Path { PathSvg { path: m.trackPath } }
    }
    Item {
        x: pi.x - 15; y: pi.y - 15; width: 30; height: 30
        Rectangle {
            anchors.centerIn: parent; width: 40; height: 40; radius: 20; color: "transparent"
            border.color: Theme.bad; border.width: 2; visible: m.supAlarm
            SequentialAnimation on opacity { running: m.supAlarm; loops: Animation.Infinite
                NumberAnimation { to: 0.2; duration: 600 } NumberAnimation { to: 1; duration: 600 } }
        }
        Rectangle { anchors.fill: parent; radius: 15; color: Theme.ink }
        Rectangle { anchors.centerIn: parent; width: 10; height: 10; radius: 5; color: m.supAlarm ? Theme.bad : "#7EE0A8" }
        Rectangle {
            x: 19; y: -8; width: 15; height: 15; radius: 3; border.color: "#FFFFFF"; border.width: 1.5
            color: Theme.blockColor(m.store.supplierCarry)
            scale: m.store.supplierCarry ? 1 : 0
            Behavior on scale { NumberAnimation { duration: 300; easing.type: Easing.OutBack } }
        }
    }

    // 가운데 카드: 공급 AGV가 지금 하는 일
    Rectangle {
        width: 166; height: 62; radius: 12; color: Theme.chip; border.color: Theme.border
        x: (m.xl + m.xr) / 2 - width / 2; y: (m.yt + m.yb) / 2 - height / 2
        Column {
            anchors.centerIn: parent; spacing: 3
            Text { anchors.horizontalCenter: parent.horizontalCenter; text: "공급 AGV"; color: Theme.muted; font.pixelSize: 12 }
            Text {
                anchors.horizontalCenter: parent.horizontalCenter
                color: m.supAlarm ? Theme.bad : Theme.ink; font.pixelSize: 15
                text: {
                    var s = m.store
                    if (m.supAlarm) return "멈춤 · 확인 필요"
                    if (s.paused) return "대기"
                    if (s.supplierPhase === "waiting_handoff") return Theme.name(s.supplierCarry) + " 들고 인계 칸 대기"
                    if (s.supplierPhase === "picking") return Theme.name(s.supplierStation) + " 칸에서 집는 중"
                    if (s.supplierPhase === "placing") return "인계 칸에 놓는 중"
                    if (s.supplierCarry) return Theme.name(s.supplierCarry) + " 들고 이동 중"
                    if (s.count("demand") > 0) return "다음 블록 찾는 중"
                    return "할 일 끝 · 대기"
                }
            }
        }
    }
}
