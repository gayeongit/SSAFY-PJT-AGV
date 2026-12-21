import QtQuick

// 진행 화면 오른쪽 (12/09): 위 NEXT 판 + 아래 적재 판(큰 숫자, 탑은 main 에서 이 판 오른쪽 위로 옮겨 옴, 쌓기 AGV, 정지)
Item {
    id: pp
    width: 282; height: 416
    property var store
    signal stop()

    NextPanel { store: pp.store }

    Rectangle { y: 113; width: 282; height: 303; radius: 18; color: Theme.panel; border.color: Theme.border }
    Text { x: 20; y: 133; text: "적재"; color: Theme.sub; font.pixelSize: 13; font.weight: Font.Medium }
    Row {
        x: 18; y: 147; spacing: 4
        Text { text: pp.store.placed; color: Theme.ink; font.pixelSize: 64; font.weight: Font.Medium; font.features: {"tnum": 1} }
        Text { anchors.baseline: parent.children[0].baseline; text: "/" + pp.store.total; color: Theme.faint; font.pixelSize: 30; font.features: {"tnum": 1} }
    }
    Text {
        x: 20; y: 225
        text: (pp.store.stage >= 0 ? (pp.store.stage + 1) + "층 · " : "") + pp.store.mmss(pp.store.elapsed)
        color: Theme.sub; font.pixelSize: 14; font.features: {"tnum": 1}
    }

    Text { x: 20; y: 300; text: pp.store.alert ? "정지 안 됨" : "쌓기 AGV"; color: pp.store.alert ? Theme.alert : Theme.muted; font.pixelSize: 12 }
    Text {
        x: 20; y: 318; width: 242; elide: Text.ElideRight; color: pp.store.alert ? Theme.alert : Theme.ink; font.pixelSize: pp.store.alert ? 13 : 16
        text: {
            var s = pp.store
            if (s.alert) return s.alert
            if (s.collectorCarry) return Theme.name(s.collectorCarry) + " 쌓는 중"
            if (s.collectorState === "collect") return "인계 칸에서 " + Theme.name(s.handoffColor) + " 가져가는 중"
            if (s.handoffColor) return Theme.name(s.handoffColor) + " 가지러 가는 중"
            return "다음 블록 기다리는 중"
        }
    }
    HoldButton { x: 20; y: 348; label: "길게 눌러 정지"; onActivated: pp.stop() }
}
