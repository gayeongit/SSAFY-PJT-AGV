import QtQuick
import QtQuick.Window
import AgvDisplay      // C++ Store (src/store.cpp)
import "qml"

Window {
    id: win
    width: 800; height: 480
    visible: true
    color: Theme.bg
    title: "테트리스"

    property string appMode: "demo"
    property string serverUrl: "http://127.0.0.1:8900"
    property string apiKey: ""
    property bool appFullscreen: false
    property int idleSeconds: 120
    visibility: appFullscreen ? Window.FullScreen : Window.Windowed

    Store { id: store; objectName: "store"; mode: win.appMode; url: win.serverUrl; key: win.apiKey }

    // 배치 (아래층부터: layout[층][칸])
    property var layout: [[null, null, null], [null, null, null], [null, null, null]]
    property string paint: "red"
    property var history: []          // 되돌리기용 이전 배치들
    property bool showDone: false
    property bool sheet: false
    property bool idle: false
    property bool detail: false       // 12/09: 진행 화면의 트랙 상세
    onScreenChanged: if (screen !== "progress") detail = false
    property real lastTouch: Date.now()
    readonly property string screen: store.open ? (store.paused ? "pause" : "progress") : (showDone ? "done" : "build")
    readonly property bool mapOn: screen === "progress" || screen === "pause"

    Connections {
        target: store
        function onCompleted() { win.showDone = true }
        function onNotice(text, error) { toast.show(text, error) }
        function onOpenChanged() { if (store.open) { win.showDone = false; win.idle = false } }
    }

    readonly property var emptyLayout: [[null, null, null], [null, null, null], [null, null, null]]
    function setLayout(L) {
        if (JSON.stringify(L) === JSON.stringify(layout)) return
        history = history.concat([layout]).slice(-30)
        layout = L
    }
    function undo() {
        if (!history.length) return
        layout = history[history.length - 1]
        history = history.slice(0, -1)
    }
    function tapSlot(slot) {
        var r = Math.floor(slot / 3), c = slot % 3
        var L = JSON.parse(JSON.stringify(layout)), fell = []
        if (L[r][c]) {
            if (L[r][c] !== paint) L[r][c] = paint                       // 다른 색: 색만 바꾸기
            else {                                                        // 같은 색: 빼고, 위 블록은 한 칸씩 내려옴
                for (var k = r; k < 2; k++) { L[k][c] = L[k + 1][c]; if (L[k][c]) fell.push(k * 3 + c) }
                L[2][c] = null
            }
        } else if (r === 0 || L[r - 1][c]) L[r][c] = paint
        setLayout(L)
        if (fell.length) tower.fallAt(fell)
    }
    function buildCells() {
        var out = []
        for (var s = 0; s < 9; s++) {
            var r = Math.floor(s / 3), c = s % 3, col = layout[r][c]
            if (col) out.push({mode: "solid", color: col})
            else if (r === 0 || layout[r - 1][c]) out.push({mode: "slot", color: paint})
            else out.push({mode: "none"})
        }
        return out
    }
    // store.units 를 직접 읽어야 상태가 바뀔 때 다시 계산된다 (C++ 함수 호출만으로는 바뀜을 추적 못 함)
    function jobCells() {
        var us = store.units, out = []
        for (var s = 0; s < 9; s++) {
            var u = null
            for (var i = 0; i < us.length; i++) if (us[i].slot === s) { u = us[i]; break }
            if (!u || u.state === "cancelled") out.push({mode: "none"})
            else if (u.state === "placed") out.push({mode: "solid", color: u.color})
            else if (u.state === "demand") out.push({mode: "ghost", color: u.color})
            else out.push({mode: "target", color: u.color})
        }
        return out
    }
    readonly property var towerCells: screen === "build" ? buildCells() : jobCells()

    Item {
        id: root
        anchors.fill: parent

        StatusBar { store: store; onOpenDevices: win.sheet = true }

        // ---------- 왼쪽 ----------
        Rectangle { x: 16; y: 48; width: 470; height: 416; radius: 18; color: Theme.panel; border.color: Theme.border }

        Item {   // 배치: 안내 + 색 고르기
            x: 16; y: 48; width: 470; height: 416
            opacity: win.screen === "build" ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 300 } }
            Text { x: 20; y: 20; text: "모양 만들기"; color: Theme.sub; font.pixelSize: 13; font.weight: Font.Medium }
            Text { x: 450 - width; y: 20; text: "빈 칸 누르면 얹기 · 같은 색 블록 누르면 빼기"; color: Theme.muted; font.pixelSize: 13 }
            Row {
                anchors.horizontalCenter: parent.horizontalCenter; y: 342; spacing: 16   // 오른쪽 시작 버튼과 가운데 높이 맞춤
                Repeater {
                    model: Theme.colors
                    Item {
                        width: 52; height: 52
                        Rectangle {
                            anchors.centerIn: parent; width: 52; height: 52; radius: 26; color: "transparent"
                            border.color: Theme.ink; border.width: 2.5; visible: win.paint === modelData
                        }
                        Rectangle { anchors.centerIn: parent; width: 40; height: 40; radius: 20; color: Theme.blockColor(modelData) }
                        TapHandler { onTapped: win.paint = modelData }
                    }
                }
                Rectangle { width: 1; height: 30; y: 11; color: Theme.border }
                IconButton {   // 전체 비우기 (빗자루)
                    icon: "broom"; enabled: win.layout.some(function(r) { return r.some(function(v) { return !!v }) })
                    onClicked: win.setLayout(win.emptyLayout)
                }
                IconButton {   // 되돌리기
                    icon: "undo"; enabled: win.history.length > 0
                    onClicked: win.undo()
                }
            }
        }

        TrackMap {
            objectName: "map"
            store: store
            detailLink: win.screen === "progress"
            onOpenDetail: win.detail = true
            y: 48; x: win.mapOn ? 16 : -24
            opacity: win.mapOn && !win.detail ? 1 : 0; visible: opacity > 0
            Behavior on x { NumberAnimation { duration: 600; easing.type: Easing.OutCubic } }
            Behavior on opacity { NumberAnimation { duration: 450 } }
        }

        Text {
            x: 36; y: 68; text: "결과"; color: Theme.sub; font.pixelSize: 13; font.weight: Font.Medium
            opacity: win.screen === "done" ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 300 } }
        }
        Confetti { x: 17; y: 49; width: 468; height: 414; running: win.screen === "done" && !win.idle; visible: running }

        // ---------- 오른쪽 ----------
        Rectangle {   // 진행 화면은 NEXT·적재 두 판을 ProgressPanel 이 직접 그린다
            x: 502; y: 48; width: 282; height: 416; radius: 18; color: Theme.panel
            border.color: win.screen === "pause" ? Theme.bad : Theme.border; border.width: win.screen === "pause" ? 1.5 : 1
            opacity: win.screen === "progress" ? 0 : 1; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 300 } }
        }
        BuildPanel {
            x: 502; y: 48; store: store; layout: win.layout
            opacity: win.screen === "build" ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 300 } }
            onStart: { win.lastTouch = Date.now(); store.startJob(win.layout) }
        }
        ProgressPanel {
            x: 502; y: 48; store: store
            opacity: win.screen === "progress" && !win.detail ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 300 } }
            onStop: store.act("pause")
        }
        PausePanel {
            x: 502; y: 48; store: store
            opacity: win.screen === "pause" ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 300 } }
            onResume: store.act("resume")
            onEnd: store.act("end")
        }
        DonePanel {
            x: 502; y: 48; store: store
            opacity: win.screen === "done" ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 300 } }
            onAgain: { win.showDone = false; win.setLayout(win.emptyLayout) }   // 되돌리기로 방금 모양 다시 불러올 수 있음
        }

        // ---------- 탑: 배치·완료에선 왼쪽 가운데 크게, 진행 중엔 오른쪽 작게 ----------
        Tower {
            id: tower
            s: 58
            cells: win.towerCells
            editable: win.screen === "build"
            showFloor: win.screen !== "done"     // 완료: 바닥 없이 쌓인 모양만 가운데에
            onSlotTapped: (slot) => win.tapSlot(slot)
            readonly property bool big: win.screen === "build" || win.screen === "done"
            transformOrigin: Item.TopLeft
            scale: big ? 1 : 0.6
            // 배치: 3층 자리 고정 / 완료: 쌓인 모양을 왼쪽 판 가운데에 / 진행: 오른쪽 작게
            readonly property bool fit: win.screen === "done"
            // 진행: 적재 판 오른쪽 위 (12/09)
            x: !big ? 502 + 270 - width * 0.6 : fit ? 16 + (470 - box.width) / 2 - box.x : 16 + (470 - width) / 2
            y: !big ? 165 : fit ? 48 + 12 + (416 - box.height) / 2 - box.y : 92
            opacity: win.screen === "pause" || win.detail ? 0 : 1
            Behavior on x { NumberAnimation { duration: 650; easing.type: Easing.InOutCubic } }
            Behavior on y { NumberAnimation { duration: 650; easing.type: Easing.InOutCubic } }
            Behavior on scale { NumberAnimation { duration: 650; easing.type: Easing.InOutCubic } }
            Behavior on opacity { NumberAnimation { duration: 300 } }
        }

        TrackDetail {
            x: 16; y: 48; store: store
            opacity: win.detail ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 250 } }
            onClose: win.detail = false
        }

        DeviceSheet {
            store: store; z: 20
            opacity: win.sheet ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 250 } }
            onClose: win.sheet = false
        }
        IdleScreen {
            store: store; z: 30
            cells: store.lastResult && store.job ? win.jobCells() : [{mode: "solid", color: "red"}, {mode: "solid", color: "blue"}, {mode: "solid", color: "red"}, {mode: "none"}, {mode: "solid", color: "green"}, {mode: "none"}, {mode: "none"}, {mode: "solid", color: "green"}, {mode: "none"}]
            opacity: win.idle ? 1 : 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 500 } }
        }

        Rectangle {
            id: toast
            z: 40
            property bool error: false
            function show(t, e) { label.text = t; error = e; opacity = 1; hide.restart() }
            anchors.horizontalCenter: parent.horizontalCenter; y: 6      // 위쪽 (아래 버튼을 가리지 않게)
            width: label.implicitWidth + 40; height: 32; radius: 16
            color: error ? Theme.bad : Theme.ink; opacity: 0; visible: opacity > 0
            Behavior on opacity { NumberAnimation { duration: 200 } }
            Text { id: label; anchors.centerIn: parent; color: "#FFFFFF"; font.pixelSize: 14 }
            Timer { id: hide; interval: 3000; onTriggered: toast.opacity = 0 }
        }

        // 아무 터치나: 대기 화면 해제 + 대기 타이머 초기화 (아래 화면으로는 그대로 전달)
        MouseArea {
            anchors.fill: parent; z: 100
            onPressed: (mouse) => {
                win.lastTouch = Date.now()
                if (win.idle) { win.idle = false; mouse.accepted = true }
                else mouse.accepted = false
            }
        }
    }

    Timer {
        interval: 1000; running: true; repeat: true
        onTriggered: if (!win.idle && !store.open && !win.sheet && Date.now() - win.lastTouch > win.idleSeconds * 1000) win.idle = true
    }
}
