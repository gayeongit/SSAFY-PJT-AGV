#include "store.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QSettings>
#include <QUuid>
#include <algorithm>
#include <cmath>

namespace {
const QStringList kOrder = {"orange", "yellow", "red", "blue", "purple", "green"};   // 화면 시계 방향
const QStringList kMoving = {"searching", "transporting"};

QVariant null() { return QVariant::fromValue(nullptr); }
bool truthy(const QVariant &v)
{
    if (!v.isValid() || v.isNull()) return false;
    if (v.typeId() == QMetaType::Bool) return v.toBool();
    if (v.typeId() == QMetaType::QString) return !v.toString().isEmpty();
    if (v.canConvert<double>() && v.typeId() != QMetaType::QVariantMap && v.typeId() != QMetaType::QVariantList)
        return v.toDouble() != 0;
    return true;
}
}

Store::Store(QObject *parent) : QObject(parent)
{
    m_timer.setInterval(1000);
    connect(&m_timer, &QTimer::timeout, this, [this] {
        if (m_mode == "live") { poll(); return; }
        if (m_demo) { m_demo->tick(); setState(m_demo->state()); }
    });
}

Store::~Store() = default;

double Store::clock() { return QDateTime::currentMSecsSinceEpoch() / 1000.0; }

void Store::componentComplete()
{
    m_complete = true;
    if (m_mode == "live") {
        m_net = new QNetworkAccessManager(this);
        loadSegments();
        poll();
    } else {
        m_demo = std::make_unique<DemoSim>();
        setState(m_demo->state());
    }
    m_timer.start();
}

void Store::setMode(const QString &v) { if (v != m_mode) { m_mode = v; emit modeChanged(); } }
void Store::setUrl(const QString &v) { if (v != m_url) { m_url = v; emit urlChanged(); } }
void Store::setKey(const QString &v) { if (v != m_key) { m_key = v; emit keyChanged(); } }
void Store::setOnline(bool v, const QString &reason)
{
    if (v == m_online && (v || reason == m_offlineReason)) return;
    m_online = v;
    if (!v) m_offlineReason = reason;
    emit onlineChanged();
}

// 키를 시뮬레이터 keys.json 에서 자동으로 읽은 경우(main.cpp 가 agvKeyFile 로 알려 줌)
// 401 이 오면 파일을 다시 읽는다: 시뮬레이터를 LCD보다 늦게 켰거나 다시 켜서 키가 바뀌었을 때 알아서 붙음
bool Store::reloadKey()
{
    const QString path = qApp->property("agvKeyFile").toString();
    if (path.isEmpty()) return false;
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return false;
    const QString k = QJsonDocument::fromJson(f.readAll()).object().value("operator").toString();
    if (k.isEmpty() || k == m_key) return false;
    qInfo("운영자 키가 바뀌어서 다시 읽음: %s", qPrintable(path));
    setKey(k);
    return true;
}

// ---------- 정리된 값 ----------
QVariant Store::st() const { return m_st.isEmpty() ? null() : QVariant(m_st); }
QVariant Store::lastResult() const { return m_lastResult.isEmpty() ? null() : QVariant(m_lastResult); }

QVariant Store::job() const
{
    const QVariant j = m_st.value("job");
    return j.typeId() == QMetaType::QVariantMap ? j : null();
}

bool Store::open() const
{
    const QVariantMap j = m_st.value("job").toMap();
    if (j.isEmpty() || truthy(j.value("deleted"))) return false;
    const QString s = j.value("status").toString();
    return s == "running" || s == "paused";
}

bool Store::paused() const { return open() && m_st.value("job").toMap().value("status").toString() == "paused"; }
QVariantList Store::units() const { return m_st.value("job").toMap().value("units").toList(); }

QVariantMap Store::stock() const
{
    const QVariantMap s = m_st.value("stock").toMap();
    if (s.isEmpty()) return {{"red", 0}, {"blue", 0}, {"green", 0}};
    return s.value("counts").toMap();
}

bool Store::stockTrusted() const { return truthy(m_st.value("stock").toMap().value("trusted")); }
QVariantList Store::blockers() const { return m_st.value("start_blockers").toList(); }

int Store::stage() const
{
    const QVariant v = m_st.value("job").toMap().value("stage");
    return (!v.isValid() || v.isNull()) ? -1 : v.toInt();
}

double Store::now() const { return m_st.value("server_time").toDouble(); }

double Store::elapsed() const
{
    const QVariantMap j = m_st.value("job").toMap();
    return j.isEmpty() ? 0 : std::max(0.0, now() - j.value("created").toDouble());
}

QString Store::supplierStation() const { return supplier().value("station").toString(); }
QString Store::supplierPhase() const { return supplier().value("phase").toString(); }
int Store::supplierDir() const { return supplier().value("heading").toString() == "counterclockwise" ? -1 : 1; }

QString Store::pauseWho() const
{
    if (!paused()) return QString();
    const QString r = m_st.value("job").toMap().value("reason").toString();
    if (r.startsWith("공급 AGV") && !r.contains("수거·적재")) return "supplier";
    if (r.startsWith("수거·적재 AGV")) return "collector";
    if (r.startsWith("운영자")) return "operator";
    return "other";
}

QString Store::collectorState() const
{
    if (!collectorCarry().isEmpty()) return "carry";
    const QString owner = m_st.value("zone").toMap().value("owner").toString();
    return (!handoffColor().isEmpty() && owner == "collector") ? "collect" : "idle";
}

QVariantMap Store::robot(const QString &id) const
{
    for (const QVariant &r : m_st.value("robots").toList())
        if (r.toMap().value("id").toString() == id) return r.toMap();
    return {{"online", false}, {"ready", false}, {"reason", "연결 대기"}};
}

int Store::count(const QString &state) const
{
    int n = 0;
    for (const QVariant &u : units()) if (u.toMap().value("state").toString() == state) n++;
    return n;
}

QString Store::colorOf(const QString &state) const
{
    for (const QVariant &u : units())
        if (u.toMap().value("state").toString() == state) return u.toMap().value("color").toString();
    return QString();
}

QVariant Store::unitAt(int slot) const
{
    for (const QVariant &u : units())
        if (u.toMap().value("slot").toInt() == slot) return u;
    return null();
}

QString Store::mmss(double sec) const
{
    const int s = std::max(0, int(std::lround(sec)));
    return QString("%1:%2").arg(s / 60, 2, 10, QChar('0')).arg(s % 60, 2, 10, QChar('0'));
}

QString Store::minsec(double sec) const
{
    const int s = int(std::lround(sec));
    return s < 60 ? QString("%1초").arg(s) : QString("%1분 %2초").arg(s / 60).arg(s % 60);
}

double Store::serverNow() const { return clock() + m_clockOffset; }

double Store::segTime(const QString &from, const QString &to) const
{
    return m_learned.value(from + ">" + to, segDefault()).toDouble();
}

// ---------- 상태 받기 ----------
void Store::setState(const QVariantMap &s)
{
    m_st = s;
    setOnline(true);
    if (s.contains("server_time")) m_clockOffset = s.value("server_time").toDouble() - clock();
    learn();
    watchPick();

    const QVariantMap j = s.value("job").toMap();
    if (!j.isEmpty()) {
        const QString id = j.value("id").toString(), status = j.value("status").toString();
        if (id != m_jobId) { m_jobId = id; m_status.clear(); m_pauseCount = 0; m_failColor.clear(); }
        if (status != m_status) {
            if (status == "paused" && m_status == "running") m_pauseCount++;
            if (status == "completed" && !m_status.isEmpty()) {
                const QDateTime d = QDateTime::fromMSecsSinceEpoch(qint64(now() * 1000));
                m_lastResult = {{"blocks", total()}, {"seconds", now() - j.value("created").toDouble()},
                                {"endedAt", d.toString("HH:mm")}};
                emit lastResultChanged();
                emit stChanged();
                m_status = status;
                emit completed();
                return;
            }
            m_status = status;
        }
    }
    emit stChanged();
}

// 공급 AGV가 다음 칸에 도착하면, 출발 시각부터 걸린 시간을 그 구간 시간으로 배운다 (기존 값과 반씩 섞음)
void Store::learn()
{
    const QVariantMap sup = supplier();
    const QString s = sup.value("station").toString();
    const double stSince = sup.value("station_since").toDouble(), phSince = sup.value("phase_since").toDouble();
    if (s != m_lastStation) {
        const int dir = supplierDir();
        const int i = kOrder.indexOf(m_lastStation);
        const QString expected = i < 0 ? QString() : kOrder[(i + dir + kOrder.size()) % kOrder.size()];
        if (m_lastMoving && m_lastDep > 0 && s == expected && stSince > 0) {
            const double d = stSince - m_lastDep;
            const QString key = m_lastStation + ">" + s;
            if (d > 0.5 && d < 120) {
                const double old = m_learned.value(key).toDouble();
                m_learned[key] = std::round((old > 0 ? old * 0.5 + d * 0.5 : d) * 100) / 100;
                if (m_mode == "live") saveSegments();
            }
        }
        m_lastStation = s;
    }
    m_lastMoving = kMoving.contains(sup.value("phase").toString());
    m_lastDep = std::max(stSince, phSince);
}

// ---------- NEXT 예상 순서 ----------
// 쌓일 순서대로: 쌓기 AGV가 든 것 -> 인계 칸 -> 공급 AGV가 든 것 -> 아직 안 집은 것(예상).
// 예상: 층마다, 공급 AGV가 진행 방향으로 돌며 처음 만나는 칸에서 그 층에 필요한 색 중 그 칸에 있는 것을 집는다고 본다.
// 한 개 집으면 놓는 칸에 내려놓고 거기서부터 다시 찾는다. 칸별 재고가 없으면(예전 서버) 슬롯 순서 그대로.
QVariantList Store::predictDemand() const
{
    struct D { int slot, layer; QString color; };
    QVector<D> left;
    for (const QVariant &v : units()) {
        const QVariantMap u = v.toMap();
        if (u.value("state").toString() == "demand")
            left.push_back({u.value("slot").toInt(), u.value("layer").toInt(), u.value("color").toString()});
    }
    std::sort(left.begin(), left.end(), [](const D &a, const D &b) { return a.layer != b.layer ? a.layer < b.layer : a.slot < b.slot; });

    const QVariantMap sts = stations();
    const QString dest = destination();
    QMap<QString, QMap<QString, int>> inv;
    for (auto it = sts.begin(); it != sts.end(); ++it) {
        const QVariantMap st = it.value().toMap();
        if (it.key() == dest || st.value("role").toString() != "pickup") continue;
        const QVariantMap i = st.value("inventory").toMap();
        for (auto c = i.begin(); c != i.end(); ++c) inv[it.key()][c.key()] = c.value().toInt();
    }
    const int dir = supplierDir();
    const QString phase = supplierPhase();
    // 지금 찾는 중이면 지금 칸부터, 들고 있거나 내려놓는 중이면 놓는 칸부터
    QString from = (phase == "searching" || phase == "idle" || phase == "completed" || phase.isEmpty()) && supplierCarry().isEmpty()
                       ? supplierStation() : dest;
    if (kOrder.indexOf(from) < 0) from = dest;

    QVariantList out;
    while (!left.isEmpty()) {
        const int layer = left.first().layer;
        int pick = -1;
        if (!inv.isEmpty() && kOrder.indexOf(from) >= 0) {
            for (int step = 0; step < kOrder.size() && pick < 0; step++) {
                const QString s = kOrder[(kOrder.indexOf(from) + dir * step + kOrder.size() * 2) % kOrder.size()];
                if (!inv.contains(s)) continue;
                for (int k = 0; k < left.size() && left[k].layer == layer; k++)
                    if (inv[s].value(left[k].color) > 0) { pick = k; inv[s][left[k].color]--; break; }
            }
        }
        if (pick < 0) pick = 0;   // 어느 칸에도 없음: 순서만 그대로
        out.push_back(QVariantMap{{"color", left[pick].color}, {"slot", left[pick].slot}, {"retry", false}});
        left.remove(pick);
        from = dest;
    }
    return out;
}

QVariantList Store::nextQueue() const
{
    QVariantList out;
    for (const QString &state : {QStringLiteral("collector_carry"), QStringLiteral("handoff"), QStringLiteral("supplier_carry")})
        for (const QVariant &v : units()) {
            const QVariantMap u = v.toMap();
            if (u.value("state").toString() == state)
                out.push_back(QVariantMap{{"color", u.value("color")}, {"slot", u.value("slot")}, {"retry", false}});
        }
    out += predictDemand();
    if (!m_failColor.isEmpty())
        for (QVariant &v : out) {
            QVariantMap m = v.toMap();
            if (m.value("color").toString() == m_failColor) { m["retry"] = true; v = m; break; }
        }
    return out;
}

void Store::watchPick()
{
    const QString phase = supplierPhase(), carry = supplierCarry();
    if (phase == "picking" && m_prevPhase != "picking") {
        // 집으려는 색: 들고 있으면 그 색, 아니면 이 칸에 있는 색 중 이번 층에 필요한 첫 색
        m_pickTarget = carry;
        if (m_pickTarget.isEmpty()) {
            const QVariantMap inv = stations().value(supplierStation()).toMap().value("inventory").toMap();
            const QVariantList d = predictDemand();
            for (const QVariant &v : d)
                if (inv.value(v.toMap().value("color").toString()).toInt() > 0) { m_pickTarget = v.toMap().value("color").toString(); break; }
            if (m_pickTarget.isEmpty() && !d.isEmpty()) m_pickTarget = d.first().toMap().value("color").toString();
        }
    }
    if (m_prevPhase == "picking" && phase != "picking" && carry.isEmpty() && !m_pickTarget.isEmpty())
        m_failColor = m_pickTarget;                                     // 못 집고 다시 찾으러 감
    if (!carry.isEmpty() && carry == m_failColor) m_failColor.clear();  // 다시 집음
    if (!open()) m_failColor.clear();
    m_prevPhase = phase;
}

// 앱 폴더 segment_times.ini, [track] times = {"서버 주소": {"orange>yellow": 13.2, ...}}
QString Store::segmentFile() const
{
    return QDir(qApp->property("agvAppDir").toString()).filePath("segment_times.ini");
}

void Store::loadSegments()
{
    QSettings ini(segmentFile(), QSettings::IniFormat);
    const QVariantMap all = QJsonDocument::fromJson(ini.value("track/times").toString().toUtf8()).toVariant().toMap();
    m_learned = all.value(m_url).toMap();
}

void Store::saveSegments()
{
    QSettings ini(segmentFile(), QSettings::IniFormat);
    QVariantMap all = QJsonDocument::fromJson(ini.value("track/times").toString().toUtf8()).toVariant().toMap();
    all[m_url] = m_learned;
    ini.setValue("track/times", QString::fromUtf8(QJsonDocument::fromVariant(all).toJson(QJsonDocument::Compact)));
    ini.sync();
}

// ---------- 동작 ----------
void Store::showAlert(const QString &text)
{
    // 서버 문구가 여러 줄(젯봇 멈춤 사유 등)이면 첫 줄만
    QString t = text.section('\n', 0, 0).trimmed();
    if (!m_alertTimer) {
        m_alertTimer = new QTimer(this);
        m_alertTimer->setSingleShot(true);
        connect(m_alertTimer, &QTimer::timeout, this, [this] { m_alert.clear(); emit alertChanged(); });
    }
    m_alert = t;
    emit alertChanged();
    emit notice(t, true);
    m_alertTimer->start(6000);
}

void Store::setDemoDrop(const QString &color)
{
    if (m_demo) { m_demo->setDrop(color); setState(m_demo->state()); }
}

void Store::startJob(const QVariantList &layout)
{
    if (m_demo) {
        const QString err = m_demo->start(layout);
        if (!err.isEmpty()) showAlert(err);
        setState(m_demo->state());
        return;
    }
    const QByteArray idem = QUuid::createUuid().toString(QUuid::Id128).toUtf8();
    post("/requests", {{"layout", layout}, {"destination", m_st.value("destination").toString()}},
         {{"Idempotency-Key", idem}});
}

void Store::act(const QString &action)
{
    const QVariantMap j = m_st.value("job").toMap();
    if (j.isEmpty()) return;
    if (m_demo) { m_demo->act(action); setState(m_demo->state()); return; }
    post("/requests/" + j.value("id").toString() + "/" + action, {{"version", j.value("version")}}, {});
}

// ---------- 실제 서버 ----------
void Store::poll()
{
    if (!m_net || m_polling) return;
    m_polling = true;
    QNetworkRequest req(QUrl(m_url + "/api/v1/state"));
    req.setRawHeader("Authorization", "Bearer " + m_key.toUtf8());
    req.setTransferTimeout(3000);
    QNetworkReply *r = m_net->get(req);
    connect(r, &QNetworkReply::finished, this, [this, r] {
        r->deleteLater();
        m_polling = false;
        const int code = r->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        if (code == 401 || code == 403) {
            if (reloadKey()) { QTimer::singleShot(0, this, &Store::poll); return; }
            setOnline(false, QStringLiteral("운영자 키가 맞지 않음"));
            return;
        }
        if (code == 0) { setOnline(false, QStringLiteral("서버 응답 없음")); return; }   // 안 켜짐·주소 틀림·시간 초과
        if (code != 200) { setOnline(false, QString("서버 오류 %1").arg(code)); return; }
        QJsonParseError err;
        const QJsonDocument doc = QJsonDocument::fromJson(r->readAll(), &err);
        if (err.error != QJsonParseError::NoError || !doc.isObject()) { setOnline(false, QStringLiteral("서버 응답 오류")); return; }
        setState(doc.object().toVariantMap());
    });
}

void Store::post(const QString &path, const QVariantMap &body, const QList<QPair<QByteArray, QByteArray>> &headers)
{
    if (!m_net) return;
    QNetworkRequest req(QUrl(m_url + "/api/v1" + path));
    req.setRawHeader("Authorization", "Bearer " + m_key.toUtf8());
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    for (const auto &h : headers) req.setRawHeader(h.first, h.second);
    req.setTransferTimeout(5000);
    QNetworkReply *r = m_net->post(req, QJsonDocument::fromVariant(body).toJson(QJsonDocument::Compact));
    connect(r, &QNetworkReply::finished, this, [this, r] {
        r->deleteLater();
        const int code = r->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        if (code >= 200 && code < 300) { poll(); return; }
        QString msg = QString("요청 실패 (%1)").arg(code);
        const QJsonDocument doc = QJsonDocument::fromJson(r->readAll());
        if (doc.isObject() && doc.object().contains("message")) msg = doc.object().value("message").toString();
        showAlert(msg);
    });
}
