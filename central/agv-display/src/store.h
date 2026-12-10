// 서버 상태(/api/v1/state)를 받아 화면에 필요한 값으로 정리하는 QML 타입 "Store".
// mode "live": 1초마다 서버에서 받아 옴 / mode "demo": DemoSim 이 같은 모양의 상태를 만든다.
// 공급 AGV 칸 사이 시간도 여기서 배우고 segment_times.ini 에 저장한다 (서버 주소별, 데모는 저장 안 함).
#pragma once

#include <QObject>
#include <QQmlParserStatus>
#include <QTimer>
#include <QVariantMap>
#include <memory>

#include "demosim.h"

class QNetworkAccessManager;

class Store : public QObject, public QQmlParserStatus
{
    Q_OBJECT
    Q_INTERFACES(QQmlParserStatus)

    Q_PROPERTY(QString mode READ mode WRITE setMode NOTIFY modeChanged)
    Q_PROPERTY(QString url READ url WRITE setUrl NOTIFY urlChanged)
    Q_PROPERTY(QString key READ key WRITE setKey NOTIFY keyChanged)

    Q_PROPERTY(QVariant st READ st NOTIFY stChanged)
    Q_PROPERTY(bool online READ online NOTIFY onlineChanged)
    Q_PROPERTY(QString offlineReason READ offlineReason NOTIFY onlineChanged)   // "" / 서버 응답 없음 / 운영자 키가 맞지 않음 …
    Q_PROPERTY(int pauseCount READ pauseCount NOTIFY stChanged)
    Q_PROPERTY(QVariant lastResult READ lastResult NOTIFY lastResultChanged)

    // 정리된 값 (st 가 바뀔 때마다 다시 계산)
    Q_PROPERTY(QVariant job READ job NOTIFY stChanged)
    Q_PROPERTY(bool open READ open NOTIFY stChanged)
    Q_PROPERTY(bool paused READ paused NOTIFY stChanged)
    Q_PROPERTY(QVariantList units READ units NOTIFY stChanged)
    Q_PROPERTY(int total READ total NOTIFY stChanged)
    Q_PROPERTY(int placed READ placed NOTIFY stChanged)
    Q_PROPERTY(QVariantMap supplier READ supplier NOTIFY stChanged)
    Q_PROPERTY(QVariantMap collector READ collector NOTIFY stChanged)
    Q_PROPERTY(QVariantMap stock READ stock NOTIFY stChanged)
    Q_PROPERTY(bool stockTrusted READ stockTrusted NOTIFY stChanged)
    Q_PROPERTY(QVariantList blockers READ blockers NOTIFY stChanged)
    Q_PROPERTY(QString supplierCarry READ supplierCarry NOTIFY stChanged)
    Q_PROPERTY(QString handoffColor READ handoffColor NOTIFY stChanged)
    Q_PROPERTY(QString collectorCarry READ collectorCarry NOTIFY stChanged)
    Q_PROPERTY(int stage READ stage NOTIFY stChanged)
    Q_PROPERTY(double now READ now NOTIFY stChanged)
    Q_PROPERTY(double elapsed READ elapsed NOTIFY stChanged)
    Q_PROPERTY(QString supplierStation READ supplierStation NOTIFY stChanged)
    Q_PROPERTY(QString supplierPhase READ supplierPhase NOTIFY stChanged)
    Q_PROPERTY(int supplierDir READ supplierDir NOTIFY stChanged)
    Q_PROPERTY(double segDefault READ segDefault NOTIFY modeChanged)
    Q_PROPERTY(QString pauseWho READ pauseWho NOTIFY stChanged)
    Q_PROPERTY(QString collectorState READ collectorState NOTIFY stChanged)
    // 12/09: 칸별 재고(젯봇 화면 등록 기준)와 NEXT 예상 순서
    Q_PROPERTY(QVariantMap stations READ stations NOTIFY stChanged)
    Q_PROPERTY(QString destination READ destination NOTIFY stChanged)
    Q_PROPERTY(QVariantList nextQueue READ nextQueue NOTIFY stChanged)
    // 12/10: 버튼을 서버가 거절한 이유 한 줄 (맨 위 알림 대신 누른 버튼 바로 위에 표시, 6초 뒤 지움)
    Q_PROPERTY(QString alert READ alert NOTIFY alertChanged)

public:
    explicit Store(QObject *parent = nullptr);
    ~Store() override;

    void classBegin() override {}
    void componentComplete() override;

    QString mode() const { return m_mode; }
    void setMode(const QString &v);
    QString url() const { return m_url; }
    void setUrl(const QString &v);
    QString key() const { return m_key; }
    void setKey(const QString &v);

    QVariant st() const;
    bool online() const { return m_online; }
    QString offlineReason() const { return m_online ? QString() : m_offlineReason; }
    int pauseCount() const { return m_pauseCount; }
    QVariant lastResult() const;

    QVariant job() const;
    bool open() const;
    bool paused() const;
    QVariantList units() const;
    int total() const { return units().size(); }
    int placed() const { return count("placed"); }
    QVariantMap supplier() const { return robot("supplier"); }
    QVariantMap collector() const { return robot("collector"); }
    QVariantMap stock() const;
    bool stockTrusted() const;
    QVariantList blockers() const;
    QString supplierCarry() const { return colorOf("supplier_carry"); }
    QString handoffColor() const { return colorOf("handoff"); }
    QString collectorCarry() const { return colorOf("collector_carry"); }
    int stage() const;
    double now() const;
    double elapsed() const;
    QString supplierStation() const;
    QString supplierPhase() const;
    int supplierDir() const;
    double segDefault() const { return m_mode == "demo" ? 3.0 : 8.0; }
    QString pauseWho() const;
    QString collectorState() const;
    QVariantMap stations() const { return supplier().value("stations").toMap(); }
    QString destination() const { return m_st.value("destination").toString(); }
    QVariantList nextQueue() const;
    QString alert() const { return m_alert; }

    Q_INVOKABLE QVariantMap robot(const QString &id) const;
    Q_INVOKABLE int count(const QString &state) const;
    Q_INVOKABLE QString colorOf(const QString &state) const;
    Q_INVOKABLE QVariant unitAt(int slot) const;
    Q_INVOKABLE QString mmss(double sec) const;
    Q_INVOKABLE QString minsec(double sec) const;
    Q_INVOKABLE double serverNow() const;
    Q_INVOKABLE double segTime(const QString &from, const QString &to) const;   // 칸 사이 예상 시간(초)

    Q_INVOKABLE void setState(const QVariantMap &s);
    Q_INVOKABLE void setDemoDrop(const QString &color);   // 데모 전용: 놓는 칸 바꿔 보기
    Q_INVOKABLE void startJob(const QVariantList &layout);
    Q_INVOKABLE void act(const QString &action);
    Q_INVOKABLE void poll();

signals:
    void modeChanged();
    void urlChanged();
    void keyChanged();
    void stChanged();
    void onlineChanged();
    void lastResultChanged();
    void completed();
    void notice(const QString &text, bool error);
    void alertChanged();

private:
    void post(const QString &path, const QVariantMap &body, const QList<QPair<QByteArray, QByteArray>> &headers);
    void setOnline(bool v, const QString &reason = QString());
    bool reloadKey();
    void learn();
    void watchPick();
    QVariantList predictDemand() const;
    QString segmentFile() const;
    void loadSegments();
    void saveSegments();
    static double clock();

    QString m_mode = "demo";
    QString m_url = "http://127.0.0.1:8900";
    QString m_key;

    QVariantMap m_st;                          // 비었으면 아직 못 받음
    bool m_online = false;
    QString m_offlineReason = QStringLiteral("서버 연결 중");
    int m_pauseCount = 0;
    QVariantMap m_lastResult;                  // {blocks, seconds, endedAt}
    QString m_jobId, m_status;
    double m_clockOffset = 0;                  // 서버 시각 - 이 기기 시각

    // 칸 사이 시간 배우기
    QVariantMap m_learned;                     // "orange>yellow": 초
    QString m_lastStation;
    double m_lastDep = 0;
    bool m_lastMoving = false;

    // 집기 실패 표시: 집는 중이던 색을 기억했다가, 못 들고 다시 찾으러 가면 그 색을 '다시 시도'로 표시
    QString m_prevPhase, m_pickTarget, m_failColor;
    QString m_alert;
    QTimer *m_alertTimer = nullptr;
    void showAlert(const QString &text);

    bool m_complete = false;
    bool m_polling = false;
    QTimer m_timer;
    QNetworkAccessManager *m_net = nullptr;
    std::unique_ptr<DemoSim> m_demo;
};
