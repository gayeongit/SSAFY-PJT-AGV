#include "demosim.h"

#include <QDateTime>
#include <QRandomGenerator>
#include <algorithm>

namespace {
const QStringList kLoop = {"orange", "yellow", "red", "blue", "purple", "green"};   // 시계 방향
}

DemoSim::DemoSim()
{
    // 실제처럼 칸 색과 블록 색은 상관없다
    m_inv["yellow"] = {{"red", 1}, {"blue", 1}, {"green", 0}};
    m_inv["red"] = {{"red", 2}, {"blue", 0}, {"green", 0}};
    m_inv["blue"] = {{"red", 0}, {"blue", 1}, {"green", 1}};
    m_inv["purple"] = {{"red", 0}, {"blue", 0}, {"green", 2}};
    m_inv["green"] = {{"red", 1}, {"blue", 1}, {"green", 1}};
    m_inv["orange"] = {{"red", 0}, {"blue", 0}, {"green", 0}};
    m_stSince = m_phSince = now();
}

int DemoSim::stockOf(const QString &color) const
{
    int n = 0;
    for (auto it = m_inv.begin(); it != m_inv.end(); ++it)
        if (it.key() != m_destination) n += it.value().value(color);
    return n;
}

double DemoSim::now() { return QDateTime::currentMSecsSinceEpoch() / 1000.0; }

void DemoSim::setPhase(const QString &p)
{
    if (m_phase != p) { m_phase = p; m_phSince = now(); }
}

void DemoSim::arrive(const QString &station) { m_station = station; m_stSince = now(); }

QString DemoSim::next(const QString &station) const
{
    return kLoop[(kLoop.indexOf(station) + 1) % kLoop.size()];
}

QVector<DemoSim::Unit *> DemoSim::unitsIn(const QString &state)
{
    QVector<Unit *> out;
    for (Unit &u : m_job.units) if (u.state == state) out.push_back(&u);
    return out;
}

int DemoSim::supplyLayer()
{
    int best = -1;
    for (const Unit &u : m_job.units)
        if (u.state == "demand" || u.state == "supplier_carry")
            best = best < 0 ? u.layer : std::min(best, u.layer);
    return best;
}

int DemoSim::stage() const
{
    int best = -1;
    for (const Unit &u : m_job.units)
        if (u.state != "placed" && u.state != "cancelled")
            best = best < 0 ? u.layer : std::min(best, u.layer);
    return best;
}

QVariantMap DemoSim::state() const
{
    QVariantMap stations;
    for (auto it = m_inv.begin(); it != m_inv.end(); ++it) {
        QVariantMap inv;
        for (auto c = it.value().begin(); c != it.value().end(); ++c) inv[c.key()] = c.value();
        stations[it.key()] = QVariantMap{{"role", it.key() == m_destination ? "dropoff" : "pickup"},
                                         {"needs_check", m_check.value(it.key())}, {"inventory", inv}};
    }
    QVariantMap supplier{{"id", "supplier"}, {"online", true}, {"ready", m_supReady}, {"mode", "simulation"},
                         {"reason", m_supReason}, {"heading", "clockwise"}, {"station", m_station},
                         {"phase", m_phase}, {"station_since", m_stSince}, {"phase_since", m_phSince},
                         {"stations", stations}};
    QVariantMap collector{{"id", "collector"}, {"online", true}, {"ready", m_colReady}, {"mode", "simulation"}, {"reason", ""}};
    QVariantMap counts;
    for (const QString &col : {QStringLiteral("red"), QStringLiteral("blue"), QStringLiteral("green")}) counts[col] = stockOf(col);

    QVariantMap s{
        {"destination", m_destination},
        {"server_time", now()},
        {"zone", QVariantMap{{"owner", m_zoneOwner.isEmpty() ? QVariant::fromValue(nullptr) : QVariant(m_zoneOwner)},
                             {"state", m_zoneOwner.isEmpty() ? "free" : "occupied"}, {"review", 0}}},
        {"robots", QVariantList{supplier, collector}},
        {"stock", QVariantMap{{"counts", counts}, {"trusted", true}}},
        {"start_blockers", QVariantList{}},
        {"job", QVariant::fromValue(nullptr)},
    };
    if (m_job.valid) {
        QVariantList units;
        int placed = 0;
        for (const Unit &u : m_job.units) {
            units.push_back(QVariantMap{{"slot", u.slot}, {"color", u.color}, {"layer", u.layer},
                                        {"state", u.state}, {"attempt", 1}});
            if (u.state == "placed") placed++;
        }
        const int st = stage();
        s["job"] = QVariantMap{
            {"id", m_job.id}, {"status", m_job.status}, {"reason", m_job.reason}, {"version", m_job.version},
            {"created", m_job.created}, {"deleted", m_job.deleted ? 1 : 0}, {"units", units},
            {"layout", m_job.layout}, {"supplied", m_job.supplied}, {"placed", placed},
            {"stage", st < 0 ? QVariant::fromValue(nullptr) : QVariant(st)},
        };
    }
    return s;
}

QString DemoSim::start(const QVariantList &layout)
{
    QVector<Unit> units;
    QMap<QString, int> need;
    for (int r = 0; r < 3 && r < layout.size(); r++) {
        const QVariantList row = layout[r].toList();
        for (int c = 0; c < 3 && c < row.size(); c++) {
            const QString color = row[c].toString();
            if (row[c].isNull() || color.isEmpty()) continue;
            units.push_back({r * 3 + c, color, r, "demand"});
            need[color]++;
        }
    }
    for (auto it = need.begin(); it != need.end(); ++it)
        if (it.value() > stockOf(it.key())) return QStringLiteral("공급 재고가 부족합니다.");

    m_job = Job();
    m_job.valid = true;
    m_job.id = QString::number(QRandomGenerator::global()->generate64(), 16);
    m_job.status = "running";
    m_job.created = now();
    m_job.units = units;
    m_job.layout = layout;
    setPhase("idle");
    m_failing = false;
    m_pickFailing = false;
    m_colState = "idle";
    return QString();
}

void DemoSim::resumeSupplier()
{
    m_supReady = true;
    m_supReason.clear();
    if (m_phase == "stopped") { m_failing = false; setPhase("completed"); }
}

void DemoSim::act(const QString &action)
{
    if (!m_job.valid) return;
    Job &j = m_job;
    if (action == "pause" && j.status == "running") { j.status = "paused"; j.reason = "운영자 정지"; }
    if (action == "resume" && j.status == "paused") { j.status = "running"; j.reason.clear(); resumeSupplier(); }
    if (action == "end") {
        j.status = "ended";
        j.deleted = true;
        for (Unit &u : j.units) {
            if (u.state == "demand") u.state = "cancelled";
            if (u.state == "supplier_carry") { u.state = "cancelled"; m_inv[m_station][u.color]++; }
        }
        m_failing = false;
        setPhase("idle");
        m_colState = "idle";
        m_zoneOwner.clear();
        m_supReady = true;
        m_supReason.clear();
    }
}

void DemoSim::setDrop(const QString &color)
{
    m_destination = color;
    arrive(color);
}

void DemoSim::tick()
{
    if (!m_job.valid) return;
    if (m_job.status == "paused" && m_autoResumeAt > 0 && now() >= m_autoResumeAt) {
        m_autoResumeAt = 0;                    // '젯봇에서 이어서 시작' -> 중앙 자동 재개
        m_job.status = "running";
        m_job.reason.clear();
        resumeSupplier();
    }
    if (m_job.status == "running") { supplierTick(); collectorTick(); }
}

void DemoSim::supplierTick()
{
    Job &j = m_job;
    if (m_phase == "idle" || m_phase == "completed") {
        if (supplyLayer() >= 0 && unitsIn("supplier_carry").isEmpty()) { setPhase("searching"); m_supWait = 0; }
        return;
    }
    if (m_phase == "picking") {
        if (++m_supWait < 2) return;
        m_supWait = 0;
        if (m_pickFailing) {                   // 못 집음: 그 칸은 '확인 필요', 다른 칸으로 계속 찾으러 감
            m_pickFailing = false;
            m_check[m_station] = true;
            setPhase("searching");
            return;
        }
        setPhase("transporting");
        return;
    }
    if (m_phase == "searching" || m_phase == "transporting") {
        if (++m_supWait < kSegSeconds) return;
        m_supWait = 0;
        arrive(next(m_station));
        if (m_phase == "searching") {
            if (m_failing) {                   // 한 바퀴 돌아 놓는 칸까지 왔는데 못 찾음 -> 정지
                if (m_station != m_destination) return;
                setPhase("stopped");
                j.status = "paused";
                j.reason = "공급 AGV 준비 해제 · 젯봇: 현재 단계의 물건을 한 바퀴 동안 수거하지 못해 작업을 정지했습니다. · 확인 후 재개";
                m_supReady = false;
                m_supReason = "젯봇: 한 바퀴 동안 초록 수거 실패";
                m_autoResumeAt = now() + 12;
                return;
            }
            if (m_station == m_destination) return;
            const int layer = supplyLayer();
            Unit *hit = nullptr;
            const auto &inv = m_inv[m_station];
            for (Unit *u : unitsIn("demand"))
                if (u->layer == layer && inv.value(u->color) > 0) { hit = u; break; }
            // 한 번은 한 바퀴 실패 -> 멈춤 화면 보기 (보라 칸에서 초록을 못 찾은 것으로)
            if (hit && m_station == "purple" && !m_failedOnce && m_pickFailedOnce) { m_failedOnce = true; m_failing = true; return; }
            if (hit && !m_pickFailedOnce) {    // 첫 집기는 실패
                m_pickFailedOnce = true;
                m_pickFailing = true;
                setPhase("picking");
                m_supWait = 0;
                return;
            }
            if (hit) {
                hit->state = "supplier_carry";
                m_inv[m_station][hit->color]--;
                m_check[m_station] = false;
                setPhase("picking");
                m_supWait = 0;
            }
        } else if (m_station == m_destination) {
            setPhase("waiting_handoff");
        }
        return;
    }
    if (m_phase == "waiting_handoff") {
        const auto carry = unitsIn("supplier_carry");
        if (unitsIn("handoff").isEmpty() && m_zoneOwner != "collector" && !carry.isEmpty()) {
            carry.first()->state = "handoff";
            j.supplied++;
            setPhase("placing");
            m_supWait = 0;
            m_zoneOwner = "supplier";
        }
        return;
    }
    if (m_phase == "placing" && ++m_supWait >= 2) { setPhase("completed"); m_zoneOwner.clear(); }
}

void DemoSim::collectorTick()
{
    Job &j = m_job;
    if (m_colState == "idle") {
        for (Unit *u : unitsIn("handoff")) {
            if (u->layer == stage() && m_zoneOwner != "supplier") {
                m_colState = "collect"; m_colWait = 0; m_zoneOwner = "collector";
                break;
            }
        }
        return;
    }
    if (m_colState == "collect" && ++m_colWait >= 3) {
        const auto h = unitsIn("handoff");
        if (!h.isEmpty()) h.first()->state = "collector_carry";
        m_zoneOwner.clear();
        m_colState = "carry";
        m_colWait = 0;
        return;
    }
    if (m_colState == "carry" && ++m_colWait >= 4) {
        const auto c = unitsIn("collector_carry");
        if (!c.isEmpty()) c.first()->state = "placed";
        m_colState = "idle";
        bool left = false;
        for (const Unit &u : j.units) if (u.state != "placed" && u.state != "cancelled") left = true;
        if (!left) { j.status = "completed"; j.deleted = true; j.reason = "작업 완료"; }
    }
}
