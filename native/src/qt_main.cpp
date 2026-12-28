#include "aiu1/app_controller.hpp"
#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
int main(int argc, char* argv[]) {
    QGuiApplication application(argc, argv);
    QGuiApplication::setApplicationName(QStringLiteral("AIU1"));
    QGuiApplication::setOrganizationName(QStringLiteral("AIU1"));
    QQmlApplicationEngine engine;
    aiu1::AppController controller;
    engine.rootContext()->setContextProperty(QStringLiteral("aiu1"), &controller);
    engine.loadFromModule(QStringLiteral("AIU1"), QStringLiteral("Main"));
    if (engine.rootObjects().isEmpty()) return 1;
    return application.exec();
}
