#pragma once
#include <QObject>
#include <cstdint>
#include <QString>
#include <QStringList>
#include <memory>
#include <vector>
#include <atomic>
#include <thread>
#include "aiu1/onnx_runtime.hpp"
namespace aiu1 {
class AppController final : public QObject {
    Q_OBJECT
    Q_PROPERTY(QStringList resolutionModes READ resolutionModes CONSTANT)
    Q_PROPERTY(QStringList powerLevels READ powerLevels CONSTANT)
    Q_PROPERTY(QStringList backendOptions READ backendOptions CONSTANT)
    Q_PROPERTY(QStringList gpuAdapters READ gpuAdapters NOTIFY diagnosticsChanged)
    Q_PROPERTY(QStringList targetWindows READ targetWindows NOTIFY diagnosticsChanged)
    Q_PROPERTY(int selectedTargetIndex READ selectedTargetIndex WRITE setSelectedTargetIndex NOTIFY settingsChanged)
    Q_PROPERTY(QString selectedResolution READ selectedResolution WRITE setSelectedResolution NOTIFY settingsChanged)
    Q_PROPERTY(QString selectedPower READ selectedPower WRITE setSelectedPower NOTIFY settingsChanged)
    Q_PROPERTY(QString selectedBackend READ selectedBackend WRITE setSelectedBackend NOTIFY settingsChanged)
    Q_PROPERTY(int selectedAdapterIndex READ selectedAdapterIndex WRITE setSelectedAdapterIndex NOTIFY settingsChanged)
    Q_PROPERTY(QString modelPath READ modelPath WRITE setModelPath NOTIFY modelPathChanged)
    Q_PROPERTY(QString datasetPath READ datasetPath WRITE setDatasetPath NOTIFY datasetPathChanged)
    Q_PROPERTY(QString previewInputPath READ previewInputPath WRITE setPreviewInputPath NOTIFY previewChanged)
    Q_PROPERTY(QString previewInputUrl READ previewInputUrl NOTIFY previewChanged)
    Q_PROPERTY(QString previewImageUrl READ previewImageUrl NOTIFY previewChanged)
    Q_PROPERTY(QString previewStatus READ previewStatus NOTIFY previewChanged)
    Q_PROPERTY(QString gpuSummary READ gpuSummary NOTIFY diagnosticsChanged)
    Q_PROPERTY(QString runtimeStatus READ runtimeStatus NOTIFY diagnosticsChanged)
    Q_PROPERTY(QString captureStatus READ captureStatus NOTIFY captureChanged)
    Q_PROPERTY(bool liveRunning READ liveRunning NOTIFY captureChanged)
    Q_PROPERTY(QString modelStatus READ modelStatus NOTIFY modelStatusChanged)
    Q_PROPERTY(bool modelValidated READ modelValidated NOTIFY modelStatusChanged)
    Q_PROPERTY(bool captureIntegrated READ captureIntegrated CONSTANT)
public:
    explicit AppController(QObject* parent = nullptr);
    ~AppController() override;
    QStringList resolutionModes() const;
    QStringList powerLevels() const;
    QStringList backendOptions() const;
    QStringList gpuAdapters() const;
    QStringList targetWindows() const;
    QString selectedResolution() const;
    QString selectedPower() const;
    QString selectedBackend() const;
    int selectedAdapterIndex() const;
    int selectedTargetIndex() const;
    QString modelPath() const;
    QString datasetPath() const;
    QString previewInputPath() const;
    QString previewInputUrl() const;
    QString previewImageUrl() const;
    QString previewStatus() const;
    QString gpuSummary() const;
    QString runtimeStatus() const;
    QString captureStatus() const;
    QString modelStatus() const;
    bool modelValidated() const noexcept;
    bool captureIntegrated() const noexcept;
    bool liveRunning() const noexcept;
    void setSelectedResolution(const QString& value);
    void setSelectedPower(const QString& value);
    void setSelectedBackend(const QString& value);
    void setSelectedAdapterIndex(int value);
    void setSelectedTargetIndex(int value);
    void setModelPath(const QString& value);
    void setDatasetPath(const QString& value);
    void invalidate_model(const QString& reason);
    void discoverAndValidateModel();
    void setPreviewInputPath(const QString& value);
    Q_INVOKABLE void refreshDiagnostics();
    Q_INVOKABLE void validateModel();
    Q_INVOKABLE void openDatasetFolder();
    Q_INVOKABLE void runStillPreview();
    Q_INVOKABLE void startLiveProcessing();
    Q_INVOKABLE void stopLiveProcessing();
signals:
    void diagnosticsChanged();
    void settingsChanged();
    void modelPathChanged();
    void datasetPathChanged();
    void previewChanged();
    void modelStatusChanged();
    void captureChanged();
private:
    QStringList gpu_adapters_;
    QStringList target_windows_;
    std::vector<int> directml_adapter_ids_;
    std::vector<std::uintptr_t> target_window_handles_;
    QString selected_resolution_{QStringLiteral("Qualidade")};
    QString selected_power_{QStringLiteral("Alta")};
    QString selected_backend_{QStringLiteral("DirectML")};
    int selected_adapter_index_{0};
    int selected_target_index_{0};
    QString model_path_;
    QString dataset_path_;
    QString preview_input_path_;
    QString preview_image_url_;
    QString preview_status_{QStringLiteral("Escolha uma imagem e valide um modelo ONNX para gerar uma prévia estática.")};
    std::uint64_t preview_generation_{0};
    QString gpu_summary_{QStringLiteral("Diagnóstico ainda não executado.")};
    QString runtime_status_;
    QString model_status_{QStringLiteral("Nenhum modelo validado nesta sessão.")};
    QString capture_status_{QStringLiteral("Selecione uma janela, valide o ONNX e inicie a prévia ao vivo.")};
    std::atomic<bool> live_stop_{false};
    std::thread live_thread_;
    bool live_running_{false};
    std::unique_ptr<OnnxRuntimeEngine> model_engine_;
    bool model_validated_{false};
};
} // namespace aiu1
