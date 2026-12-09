pragma Singleton
import QtQuick

QtObject {
    readonly property color bg: "#F4F5F7"
    readonly property color panel: "#FFFFFF"
    readonly property color border: "#E3E6EB"
    readonly property color line: "#EEF0F3"
    readonly property color chip: "#F7F8FA"
    readonly property color ink: "#1B2029"
    readonly property color sub: "#5A626E"
    readonly property color muted: "#8A94A6"
    readonly property color faint: "#B4BCC8"
    readonly property color track: "#E9ECF0"
    readonly property color trackDash: "#C9CFD8"
    readonly property color floor: "#EEF0F3"

    readonly property color ok: "#2E9E6A"
    readonly property color okBg: "#E7F6EC"
    readonly property color warn: "#B9770E"
    readonly property color alert: "#E5736F"        // 12/09: 재시도·확인 필요 표시 (정지 버튼 빨강을 살짝 연하게)
    readonly property color warnBg: "#FFF4DE"
    readonly property color warnLine: "#E8C36A"
    readonly property color bad: "#D64541"
    readonly property color badBg: "#FDECEC"

    // block faces: top, left, right
    readonly property var block: ({
        red: ["#F07A72", "#E5534B", "#B83A33"],
        blue: ["#7AB0F0", "#4A8FE7", "#2F6BBE"],
        green: ["#6FCF9F", "#3FB27F", "#2A8A5E"]
    })
    readonly property var station: ({
        red: "#E5534B", blue: "#4A8FE7", purple: "#8E6BD8",
        green: "#3FB27F", yellow: "#E9B949", orange: "#F08A3C"
    })
    readonly property var names: ({
        red: "빨강", blue: "파랑", green: "초록",
        purple: "보라", yellow: "노랑", orange: "주황"
    })
    readonly property var colors: ["red", "blue", "green"]

    // 12/09: 로봇 연결 상태 색 (위 상태 줄 점과 맵의 로봇 가운데 점이 같이 씀)
    // 빨강: 서버·로봇 연결 끊김 또는 그 로봇 때문에 멈춤 / 노랑: 연결됐지만 준비 안 됨 / 초록: 준비됨
    function robotColor(store, r, who) {
        if (!store || !store.online || !r || !r.online) return bad
        if (store.pauseWho === who) return bad
        return r.ready ? ok : "#E0A030"
    }
    function blockColor(c) { return c && block[c] ? block[c][1] : faint }
    function name(c) { return names[c] || c || "" }
}
