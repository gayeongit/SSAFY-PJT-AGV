// 테트리스 · LCD 화면 (Qt 6 C++ + QML)
//
//   agv_display                          데모 (서버 없이 가짜 작업이 돌아감)
//   agv_display --live                   시뮬레이터/라즈베리파이 서버에 붙기 (127.0.0.1:8900)
//   agv_display --live --url http://라즈베리파이IP:8900 --key 운영자키
//   agv_display --fullscreen             LCD 전체 화면
//
// 화면(main.qml, qml/)은 실행 파일과 따로 두고 시작할 때 읽는다. 화면만 고칠 때는 다시 빌드할 필요 없음.
// 운영자 키는 --key 로 주거나, 비우면 저장소의 sim/logs/keys.json (시뮬레이터 키)을 찾아서 읽는다.

#include <QCommandLineParser>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QFont>
#include <QFontDatabase>
#include <QGuiApplication>
#include <QJsonDocument>
#include <QJsonObject>
#include <QQmlApplicationEngine>
#include <QSurfaceFormat>
#include <QUrl>
#include <QtQml>

#include "store.h"

#ifndef AGV_DISPLAY_SOURCE_DIR
#define AGV_DISPLAY_SOURCE_DIR ""
#endif

// main.qml 이 있는 앱 폴더: --qml-dir, 실행 파일 폴더와 그 위 두 단계, 빌드할 때의 소스 폴더 순서로 찾는다
static QString findAppDir(const QString &given)
{
    QStringList candidates;
    if (!given.isEmpty()) candidates << given;
    QDir exe(QCoreApplication::applicationDirPath());
    for (int i = 0; i < 3; i++) { candidates << exe.absolutePath(); if (!exe.cdUp()) break; }
    candidates << QStringLiteral(AGV_DISPLAY_SOURCE_DIR);
    for (const QString &c : candidates)
        if (!c.isEmpty() && QFileInfo::exists(QDir(c).filePath("main.qml"))) return QDir(c).absolutePath();
    return QString();
}

// 저장소 안(central/agv-display)이면 저장소의 sim/logs/keys.json (시뮬레이터가 켤 때마다 새로 씀)
static QStringList keyFiles(const QString &appDir)
{
    const QDir app(appDir);
    return {
        app.filePath("../../sim/logs/keys.json"),
        app.filePath("../SSAFY-PJT-AGV/sim/logs/keys.json"),
        app.filePath("../../SSAFY-PJT-AGV/sim/logs/keys.json"),
        app.filePath("../sim/logs/keys.json"),
    };
}

// 찾은 키와 그 파일. 없으면 키는 비우고 파일은 저장소 자리(시뮬레이터를 나중에 켜면 거기 생김)
static QPair<QString, QString> findKey(const QString &appDir)
{
    const QStringList paths = keyFiles(appDir);
    for (const QString &p : paths) {
        QFile f(p);
        if (!f.open(QIODevice::ReadOnly)) continue;
        const QJsonObject o = QJsonDocument::fromJson(f.readAll()).object();
        if (o.contains("operator")) return {o.value("operator").toString(), QFileInfo(p).absoluteFilePath()};
    }
    return {QString(), QFileInfo(paths.first()).absoluteFilePath()};
}

int main(int argc, char *argv[])
{
    // 4x 멀티샘플링: 아이콘·블록 모서리·트랙 같은 도형 선이 계단처럼 깨지지 않게
    QSurfaceFormat fmt;
    fmt.setSamples(4);
    QSurfaceFormat::setDefaultFormat(fmt);

    QGuiApplication app(argc, argv);
    app.setApplicationName("agv_display");

    QCommandLineParser p;
    p.setApplicationDescription("테트리스 · LCD 화면");
    p.addHelpOption();
    p.addOptions({
        {"live", "실제 서버에 붙기 (없으면 데모)"},
        {"url", "서버 주소", "url", "http://127.0.0.1:8900"},
        {"key", "운영자 키 (비우면 sim/logs/keys.json)", "key"},
        {"fullscreen", "전체 화면 (LCD)"},
        {"idle", "터치 없이 이 시간(초)이 지나면 대기 화면", "sec", "120"},
        {"qml-dir", "main.qml 이 있는 폴더 (기본: 자동으로 찾음)", "dir"},
    });
    p.process(app);

    const QString appDir = findAppDir(p.value("qml-dir"));
    if (appDir.isEmpty()) {
        qCritical("main.qml 을 찾지 못했습니다. --qml-dir 로 agv-display 폴더를 알려 주세요.");
        return 1;
    }
    app.setProperty("agvAppDir", appDir);       // Store 가 segment_times.ini 를 여기에 저장

    const QDir fonts(QDir(appDir).filePath("fonts"));
    for (const QString &f : fonts.entryList({"*.otf", "*.ttf"}, QDir::Files, QDir::Name))
        QFontDatabase::addApplicationFont(fonts.filePath(f));
    app.setFont(QFont("Pretendard", 14));

    qmlRegisterType<Store>("AgvDisplay", 1, 0, "Store");

    const bool live = p.isSet("live");
    QString url = p.value("url");
    while (url.endsWith('/')) url.chop(1);
    QString key = p.value("key");
    if (live && !p.isSet("key")) {
        // 시뮬레이터 키 자동: 키가 틀리면(401) Store 가 이 파일을 다시 읽음 → LCD를 시뮬레이터보다 먼저 켜도 됨
        const auto found = findKey(appDir);
        key = found.first;
        app.setProperty("agvKeyFile", found.second);
    }

    QQmlApplicationEngine engine;
    engine.setInitialProperties({
        {"appMode", live ? "live" : "demo"},
        {"serverUrl", url},
        {"apiKey", key},
        {"appFullscreen", p.isSet("fullscreen")},
        {"idleSeconds", p.value("idle").toInt()},
    });
    engine.load(QUrl::fromLocalFile(QDir(appDir).filePath("main.qml")));
    if (engine.rootObjects().isEmpty()) return 1;
    return app.exec();
}
