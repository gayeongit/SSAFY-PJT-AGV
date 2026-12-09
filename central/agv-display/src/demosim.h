// 데모: 서버 없이 /api/v1/state 와 같은 모양의 상태를 만들어 1초마다 진행시킨다.
// 공급 AGV 단계 이름은 실제 젯봇과 같다: searching / picking / transporting / waiting_handoff / placing / completed / stopped
#pragma once

#include <QString>
#include <QVariantMap>
#include <QVector>
#include <QMap>

class DemoSim
{
public:
    DemoSim();

    QVariantMap state() const;                 // 화면에 넘길 상태 (서버 /state 와 같은 키)
    void tick();                               // 1초 진행
    QString start(const QVariantList &layout); // 성공하면 빈 문자열, 실패하면 알림 문구
    void act(const QString &action);           // pause / resume / end
    void setDrop(const QString &color);        // 놓는 칸 바꿔 보기

private:
    struct Unit { int slot; QString color; int layer; QString state; };
    struct Job {
        QString id, status, reason;
        double created = 0;
        bool deleted = false;
        int version = 1, supplied = 0;
        QVector<Unit> units;
        QVariantList layout;
        bool valid = false;
    };

    static double now();
    void setPhase(const QString &p);
    void arrive(const QString &station);
    QString next(const QString &station) const;
    QVector<Unit *> unitsIn(const QString &state);
    int supplyLayer();
    int stage() const;
    void resumeSupplier();
    void supplierTick();
    void collectorTick();

    // 세계
    QString m_destination = "orange";
    QMap<QString, int> m_stock;
    QString m_zoneOwner;                       // "", "supplier", "collector"
    bool m_supReady = true, m_colReady = true;
    QString m_supReason;
    Job m_job;

    // 공급 AGV
    QString m_phase = "idle", m_station = "orange";
    double m_stSince = 0, m_phSince = 0;
    int m_supWait = 0;
    bool m_failing = false, m_failedOnce = false;
    double m_autoResumeAt = 0;

    // 쌓기 AGV
    QString m_colState = "idle";
    int m_colWait = 0;

    static constexpr int kSegSeconds = 3;      // 칸 사이 3초
};
