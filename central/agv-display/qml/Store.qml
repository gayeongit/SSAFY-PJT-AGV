import QtQuick

// 서버 상태(/api/v1/state)를 받아 화면에 필요한 값으로 정리한다.
// mode "demo": 서버 없이 같은 모양의 가짜 상태를 만들어 1초마다 진행시킨다.
Item {
    id: store
    property string mode: "demo"
    property string url: "http://127.0.0.1:8900"
    property string key: ""

    property var st: null
    property bool online: false
    property int pauseCount: 0
    property var lastResult: null        // {blocks, seconds, endedAt}
    property string _jobId: ""
    property string _status: ""

    signal completed()
    signal notice(string text, bool error)

    // ---------- 정리된 값 ----------
    readonly property var job: st && st.job ? st.job : null
    readonly property bool open: !!job && !job.deleted && (job.status === "running" || job.status === "paused")
    readonly property bool paused: open && job.status === "paused"
    readonly property var units: job ? job.units : []
    readonly property int total: units.length
    readonly property int placed: count("placed")
    readonly property var supplier: robot("supplier")
    readonly property var collector: robot("collector")
    readonly property var stock: st && st.stock ? st.stock.counts : ({red: 0, blue: 0, green: 0})
    readonly property bool stockTrusted: !!(st && st.stock && st.stock.trusted)
    readonly property var blockers: st && st.start_blockers ? st.start_blockers : []
    readonly property string supplierCarry: colorOf("supplier_carry")
    readonly property string handoffColor: colorOf("handoff")
    readonly property string collectorCarry: colorOf("collector_carry")
    readonly property int stage: job && job.stage !== null && job.stage !== undefined ? job.stage : -1
    readonly property real now: st ? st.server_time : 0
    readonly property real elapsed: job ? Math.max(0, now - job.created) : 0
    readonly property string supplierStation: supplier.station || ""
    readonly property string supplierPhase: supplier.phase || ""
    readonly property int supplierDir: supplier.heading === "counterclockwise" ? -1 : 1     // 젯봇 진행 방향 (기본 시계)
    readonly property real segDefault: mode === "demo" ? 3 : 8      // 칸 사이 예상 시간(초), 맵이 실제 도착 시각으로 다시 배움
    property real clockOffset: 0                                     // 서버 시각 - 이 기기 시각
    function serverNow() { return Date.now() / 1000 + clockOffset }
    readonly property string pauseWho: !paused ? "" :
        job.reason.indexOf("공급 AGV") === 0 && job.reason.indexOf("수거·적재") < 0 ? "supplier" :
        job.reason.indexOf("수거·적재 AGV") === 0 ? "collector" :
        job.reason.indexOf("운영자") === 0 ? "operator" : "other"
    readonly property string collectorState: collectorCarry ? "carry" :
        (handoffColor && st && st.zone && st.zone.owner === "collector") ? "collect" : "idle"

    function robot(id) {
        var rs = st && st.robots ? st.robots : []
        for (var i = 0; i < rs.length; i++) if (rs[i].id === id) return rs[i]
        return {online: false, ready: false, reason: "연결 대기"}
    }
    function count(state) {
        var n = 0
        for (var i = 0; i < units.length; i++) if (units[i].state === state) n++
        return n
    }
    function colorOf(state) {
        for (var i = 0; i < units.length; i++) if (units[i].state === state) return units[i].color
        return ""
    }
    function unitAt(slot) {
        for (var i = 0; i < units.length; i++) if (units[i].slot === slot) return units[i]
        return null
    }
    function mmss(sec) {
        sec = Math.max(0, Math.round(sec))
        var m = Math.floor(sec / 60), s = sec % 60
        return (m < 10 ? "0" : "") + m + ":" + (s < 10 ? "0" : "") + s
    }
    function minsec(sec) {
        sec = Math.round(sec)
        return sec < 60 ? sec + "초" : Math.floor(sec / 60) + "분 " + (sec % 60) + "초"
    }

    function setState(s) {
        st = s
        online = true
        if (s.server_time) clockOffset = s.server_time - Date.now() / 1000
        if (!job) return
        if (job.id !== _jobId) { _jobId = job.id; _status = ""; pauseCount = 0 }
        if (job.status !== _status) {
            if (job.status === "paused" && _status === "running") pauseCount++
            if (job.status === "completed" && _status !== "") {
                var d = new Date(now * 1000)
                lastResult = {blocks: total, seconds: now - job.created,
                              endedAt: (d.getHours() < 10 ? "0" : "") + d.getHours() + ":" + (d.getMinutes() < 10 ? "0" : "") + d.getMinutes()}
                completed()
            }
            _status = job.status
        }
    }

    // ---------- 동작 ----------
    // 데모 전용: 놓는 칸 바꿔 보기 (실제 서버에선 젯봇이 정한 destination 을 그대로 씀)
    function setDemoDrop(c) { if (mode === "demo") { demo.d.destination = c; demo.arrive(c); demo.push() } }
    function startJob(layout) {
        if (mode === "demo") return demo.start(layout)
        post("/requests", {layout: layout, destination: st ? st.destination : ""},
             {"Idempotency-Key": Math.random().toString(16).slice(2) + Date.now().toString(16)})
    }
    function act(action) {
        if (!job) return
        if (mode === "demo") return demo.act(action)
        post("/requests/" + job.id + "/" + action, {version: job.version}, {})
    }

    // ---------- 실제 서버 ----------
    function post(path, body, headers) {
        var x = new XMLHttpRequest()
        x.onreadystatechange = function() {
            if (x.readyState !== XMLHttpRequest.DONE) return
            if (x.status >= 200 && x.status < 300) { poll(); return }
            var msg = "요청 실패 (" + x.status + ")"
            try { msg = JSON.parse(x.responseText).message || msg } catch (e) {}
            notice(msg, true)
        }
        x.open("POST", url + "/api/v1" + path)
        x.setRequestHeader("Authorization", "Bearer " + key)
        x.setRequestHeader("Content-Type", "application/json")
        for (var k in headers) x.setRequestHeader(k, headers[k])
        x.send(JSON.stringify(body))
    }
    function poll() {
        var x = new XMLHttpRequest()
        x.onreadystatechange = function() {
            if (x.readyState !== XMLHttpRequest.DONE) return
            if (x.status === 200) {
                try { setState(JSON.parse(x.responseText)) } catch (e) { online = false }
            } else online = false
        }
        x.open("GET", url + "/api/v1/state")
        x.setRequestHeader("Authorization", "Bearer " + key)
        x.send()
    }
    Timer {
        running: store.mode === "live"; repeat: true; interval: 1000; triggeredOnStart: true
        onTriggered: store.poll()
    }

    // ---------- 데모: 서버 없이 같은 모양의 상태를 만든다 ----------
    // 공급 AGV 단계 이름은 실제 젯봇과 같다: searching / picking / transporting / waiting_handoff / placing / completed / stopped
    Item {
        id: demo
        property var d: null
        property var sup: ({phase: "idle", station: "orange", stSince: 0, phSince: 0, wait: 0, failing: false})
        property var col: ({state: "idle", wait: 0})
        property bool failedOnce: false
        property real autoResumeAt: 0
        readonly property int seg: 3                 // 칸 사이 3초
        readonly property var loop: ["orange", "yellow", "red", "blue", "purple", "green"]   // 시계 방향

        function init() {
            d = {destination: "orange", server_time: Date.now() / 1000, zone: {owner: null, state: "free", review: 0},
                 robots: [{id: "supplier", online: true, ready: true, mode: "simulation", reason: "", heading: "clockwise"},
                          {id: "collector", online: true, ready: true, mode: "simulation", reason: ""}],
                 stock: {counts: {red: 5, blue: 3, green: 4}, trusted: true}, start_blockers: [], job: null}
            sup.stSince = sup.phSince = Date.now() / 1000
            push()
        }
        function setPhase(p) { if (sup.phase !== p) { sup.phase = p; sup.phSince = Date.now() / 1000 } }
        function arrive(n) { sup.station = n; sup.stSince = Date.now() / 1000 }
        function push() {
            d.server_time = Date.now() / 1000
            var r = d.robots[0]
            r.station = sup.station; r.phase = sup.phase; r.station_since = sup.stSince; r.phase_since = sup.phSince
            if (d.job) {
                var j = d.job, left = []
                j.placed = 0
                for (var i = 0; i < j.units.length; i++) {
                    if (j.units[i].state === "placed") j.placed++
                    else if (j.units[i].state !== "cancelled") left.push(j.units[i].layer)
                }
                j.stage = left.length ? Math.min.apply(null, left) : null
            }
            store.setState(JSON.parse(JSON.stringify(d)))
        }
        function units(state) { return d.job ? d.job.units.filter(function(u) { return u.state === state }) : [] }
        function supplyLayer() {
            var l = units("demand").concat(units("supplier_carry")).map(function(u) { return u.layer })
            return l.length ? Math.min.apply(null, l) : -1
        }
        function start(layout) {
            var us = [], need = {red: 0, blue: 0, green: 0}
            for (var r = 0; r < 3; r++) for (var c = 0; c < 3; c++) if (layout[r][c]) {
                us.push({slot: r * 3 + c, color: layout[r][c], layer: r, state: "demand", attempt: 1})
                need[layout[r][c]]++
            }
            for (var k in need) if (need[k] > d.stock.counts[k]) { store.notice("공급 재고가 부족합니다.", true); return }
            d.job = {id: Math.random().toString(16).slice(2), status: "running", reason: "", version: 1,
                     created: Date.now() / 1000, deleted: 0, units: us, layout: layout, supplied: 0}
            setPhase("idle"); sup.failing = false; col.state = "idle"
            push()
        }
        function resumeSupplier() {
            d.robots[0].ready = true; d.robots[0].reason = ""
            if (sup.phase === "stopped") { sup.failing = false; setPhase("completed") }
        }
        function act(a) {
            var j = d.job
            if (a === "pause" && j.status === "running") { j.status = "paused"; j.reason = "운영자 정지" }
            if (a === "resume" && j.status === "paused") { j.status = "running"; j.reason = ""; resumeSupplier() }
            if (a === "end") {
                j.status = "ended"; j.deleted = 1
                j.units.forEach(function(u) {
                    if (u.state === "demand") u.state = "cancelled"
                    if (u.state === "supplier_carry") { u.state = "cancelled"; d.stock.counts[u.color]++ }
                })
                sup.failing = false; setPhase("idle"); col.state = "idle"; d.zone.owner = null
                d.robots[0].ready = true; d.robots[0].reason = ""
            }
            push()
        }
        function next(st) { return loop[(loop.indexOf(st) + 1) % loop.length] }
        function tick() {
            if (!d) return
            var j = d.job
            if (j && j.status === "paused" && autoResumeAt && Date.now() / 1000 >= autoResumeAt) {
                autoResumeAt = 0                     // '젯봇에서 이어서 시작' -> 중앙 자동 재개
                j.status = "running"; j.reason = ""; resumeSupplier()
            }
            if (j && j.status === "running") { supplierTick(j); collectorTick(j) }
            push()
        }
        function supplierTick(j) {
            var s = sup
            if (s.phase === "idle" || s.phase === "completed") {
                if (supplyLayer() >= 0 && !units("supplier_carry").length) { setPhase("searching"); s.wait = 0 }
                return
            }
            if (s.phase === "picking") { if (++s.wait >= 2) { setPhase("transporting"); s.wait = 0 } return }
            if (s.phase === "searching" || s.phase === "transporting") {
                if (++s.wait < seg) return
                s.wait = 0
                arrive(next(s.station))
                if (s.phase === "searching") {
                    if (s.failing) {                   // 한 바퀴 돌아 놓는 칸까지 왔는데 못 찾음 -> 정지
                        if (s.station !== d.destination) return
                        setPhase("stopped")
                        j.status = "paused"
                        j.reason = "공급 AGV 준비 해제 · 젯봇: 현재 단계의 물건을 한 바퀴 동안 수거하지 못해 작업을 정지했습니다. · 확인 후 재개"
                        d.robots[0].ready = false
                        d.robots[0].reason = "젯봇: 한 바퀴 동안 초록 수거 실패"
                        autoResumeAt = Date.now() / 1000 + 12
                        return
                    }
                    var want = units("demand").filter(function(u) { return u.layer === supplyLayer() })
                    var hit = want.filter(function(u) { return u.color === s.station })
                    if (hit.length && s.station === "green" && !failedOnce) { failedOnce = true; s.failing = true; return }
                    if (hit.length) {
                        hit[0].state = "supplier_carry"; d.stock.counts[hit[0].color]--
                        setPhase("picking"); s.wait = 0
                    }
                } else if (s.station === d.destination) setPhase("waiting_handoff")
                return
            }
            if (s.phase === "waiting_handoff") {
                if (!units("handoff").length && d.zone.owner !== "collector") {
                    var u = units("supplier_carry")[0]
                    u.state = "handoff"; j.supplied++
                    setPhase("placing"); s.wait = 0; d.zone.owner = "supplier"
                }
                return
            }
            if (s.phase === "placing" && ++s.wait >= 2) { setPhase("completed"); d.zone.owner = null }
        }
        function collectorTick(j) {
            var c = col
            if (c.state === "idle") {
                var h = units("handoff").filter(function(u) { return u.layer === j.stage })
                if (h.length && d.zone.owner !== "supplier") { c.state = "collect"; c.wait = 0; d.zone.owner = "collector" }
                return
            }
            if (c.state === "collect" && ++c.wait >= 3) {
                units("handoff")[0].state = "collector_carry"; d.zone.owner = null
                c.state = "carry"; c.wait = 0
                return
            }
            if (c.state === "carry" && ++c.wait >= 4) {
                units("collector_carry")[0].state = "placed"
                c.state = "idle"
                var left = j.units.filter(function(u) { return u.state !== "placed" && u.state !== "cancelled" })
                if (!left.length) { j.status = "completed"; j.deleted = 1; j.reason = "작업 완료" }
            }
        }
    }
    Timer {
        running: store.mode === "demo"; repeat: true; interval: 1000
        onTriggered: demo.tick()
    }
    Component.onCompleted: if (mode === "demo") demo.init()
}
