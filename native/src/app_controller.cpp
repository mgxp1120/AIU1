#include "aiu1/app_controller.hpp"
#include "aiu1/config.hpp"
#include "aiu1/gpu_device.hpp"
#include "aiu1/tensor_contract.hpp"
#include "aiu1/window_catalog.hpp"
#include <QDesktopServices>
#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QUrl>
#include <exception>
#include <utility>
#include <vector>

namespace aiu1 {
namespace {
QString shape_text(const std::vector<std::int64_t>& shape) {
    QStringList values;
    for (const auto dimension : shape) values.push_back(QString::number(dimension));
    return QStringLiteral("[") + values.join(QStringLiteral(", ")) + QStringLiteral("]");
}
QString bytes_text(std::uint64_t bytes) {
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    return QStringLiteral("%1 GiB").arg(gib, 0, 'f', 2);
}
QString providers_text(const std::vector<std::string>& providers) {
    QStringList values;
    for (const auto& provider : providers) values.push_back(QString::fromStdString(provider));
    return values.isEmpty() ? QStringLiteral("nenhum provider reportado")
                            : values.join(QStringLiteral(", "));
}
}

AppController::AppController(QObject* parent)
    : QObject(parent), dataset_path_(QDir::current().filePath(QStringLiteral("datasets/aiu1"))) {
    refreshDiagnostics();
}
QStringList AppController::resolutionModes() const {
    return {QStringLiteral("Qualidade"), QStringLiteral("Equilibrado"), QStringLiteral("Desempenho")};
}
QStringList AppController::powerLevels() const {
    return {QStringLiteral("Desativada"), QStringLiteral("Leve"), QStringLiteral("Equilibrada"),
            QStringLiteral("Alta"), QStringLiteral("Máxima")};
}
QStringList AppController::backendOptions() const {
    return {QStringLiteral("DirectML"), QStringLiteral("CPU")};
}
QStringList AppController::gpuAdapters() const { return gpu_adapters_; }
QStringList AppController::targetWindows() const { return target_windows_; }
QString AppController::selectedResolution() const { return selected_resolution_; }
QString AppController::selectedPower() const { return selected_power_; }
QString AppController::selectedBackend() const { return selected_backend_; }
int AppController::selectedAdapterIndex() const { return selected_adapter_index_; }
QString AppController::modelPath() const { return model_path_; }
QString AppController::datasetPath() const { return dataset_path_; }
QString AppController::gpuSummary() const { return gpu_summary_; }
QString AppController::runtimeStatus() const { return runtime_status_; }
QString AppController::captureStatus() const {
    return QStringLiteral("Camada de captura implementada; captura contínua, inferência e apresentação ainda não estão conectadas.");
}
QString AppController::modelStatus() const { return model_status_; }
bool AppController::modelValidated() const noexcept { return model_validated_; }
bool AppController::captureIntegrated() const noexcept { return false; }

void AppController::setSelectedResolution(const QString& value) {
    if (resolutionModes().contains(value) && selected_resolution_ != value) {
        selected_resolution_ = value;
        emit settingsChanged();
    }
}
void AppController::setSelectedPower(const QString& value) {
    if (powerLevels().contains(value) && selected_power_ != value) {
        selected_power_ = value;
        emit settingsChanged();
    }
}
void AppController::setSelectedBackend(const QString& value) {
    if (backendOptions().contains(value) && selected_backend_ != value) {
        selected_backend_ = value;
        emit settingsChanged();
    }
}
void AppController::setSelectedAdapterIndex(int value) {
    if (value >= 0 && value < gpu_adapters_.size() && selected_adapter_index_ != value) {
        selected_adapter_index_ = value;
        emit settingsChanged();
    }
}
void AppController::setModelPath(const QString& value) {
    if (model_path_ == value) return;
    model_path_ = value;
    model_engine_.reset();
    model_validated_ = false;
    model_status_ = QStringLiteral("Caminho alterado. Valide o novo arquivo ONNX.");
    emit modelPathChanged();
    emit modelStatusChanged();
}
void AppController::setDatasetPath(const QString& value) {
    if (dataset_path_ == value) return;
    dataset_path_ = value;
    emit datasetPathChanged();
}

void AppController::refreshDiagnostics() {
    gpu_adapters_.clear();
    directml_adapter_ids_.clear();
    target_windows_.clear();
    try {
        const auto adapters = enumerate_gpu_adapters();
        QStringList lines;
        for (const auto& adapter : adapters) {
            if (adapter.software_adapter) continue;
            const QString label = QStringLiteral("DXGI %1 · %2 · %3")
                .arg(adapter.adapter_index)
                .arg(QString::fromStdWString(adapter.name))
                .arg(bytes_text(adapter.dedicated_video_memory_bytes));
            gpu_adapters_.push_back(label);
            directml_adapter_ids_.push_back(static_cast<int>(adapter.adapter_index));
            lines.push_back(label + (adapter.d3d11_device_created
                ? QStringLiteral(" · D3D11 OK") : QStringLiteral(" · D3D11 indisponível")));
        }
        gpu_summary_ = lines.isEmpty()
            ? QStringLiteral("Nenhuma GPU física enumerada. O ambiente pode expor apenas adaptadores virtuais.")
            : lines.join(QStringLiteral("\n"));
        if (selected_adapter_index_ >= gpu_adapters_.size()) selected_adapter_index_ = 0;
    } catch (const std::exception& error) {
        gpu_summary_ = QStringLiteral("Falha ao enumerar DXGI: %1").arg(QString::fromUtf8(error.what()));
    }
    try {
        for (const auto& window : enumerate_target_windows()) {
            const QString title = window.title.empty() ? QStringLiteral("(janela sem título)")
                                                        : QString::fromStdWString(window.title);
            target_windows_.push_back(QStringLiteral("%1 · %2×%3 · PID %4")
                .arg(title).arg(window.client_width).arg(window.client_height).arg(window.process_id));
        }
        if (target_windows_.isEmpty()) target_windows_.push_back(QStringLiteral("Nenhuma janela candidata encontrada"));
    } catch (...) {
        target_windows_.push_back(QStringLiteral("Falha ao enumerar janelas"));
    }
    if (OnnxRuntimeEngine::is_compiled()) {
        runtime_status_ = QStringLiteral("ONNX Runtime incluído · Providers: %1")
            .arg(providers_text(OnnxRuntimeEngine::available_providers()));
    } else {
        runtime_status_ = QStringLiteral("ONNX Runtime não incluído neste build. Configure o pacote nativo para validar modelos.");
    }
    emit diagnosticsChanged();
}

void AppController::validateModel() {
    if (!OnnxRuntimeEngine::is_compiled()) {
        model_validated_ = false;
        model_status_ = QStringLiteral("Este build não inclui ONNX Runtime. Configure Microsoft.ML.OnnxRuntime.DirectML e recompile.");
        emit modelStatusChanged();
        return;
    }
    const QFileInfo file_info(model_path_);
    if (model_path_.trimmed().isEmpty() || !file_info.isFile() ||
        file_info.suffix().compare(QStringLiteral("onnx"), Qt::CaseInsensitive) != 0) {
        model_validated_ = false;
        model_status_ = QStringLiteral("Selecione um arquivo .onnx existente.");
        emit modelStatusChanged();
        return;
    }
    try {
        auto candidate = std::make_unique<OnnxRuntimeEngine>();
        std::optional<int> adapter;
        if (selected_backend_ == QStringLiteral("DirectML")) {
            if (directml_adapter_ids_.empty()) throw std::runtime_error("Nenhum adaptador físico disponível para DirectML.");
            adapter = directml_adapter_ids_.at(static_cast<std::size_t>(selected_adapter_index_));
        }
        candidate->load(model_path_.toStdWString(), adapter);
        const auto info = candidate->model_info();
        if (!info.has_value()) throw std::runtime_error("O runtime não retornou metadados do grafo.");
        auto input_shape = info->input_shape;
        if (input_shape.size() != 4) throw std::runtime_error("O modelo não usa tensor NCHW de quatro dimensões.");
        if (input_shape[0] == -1) input_shape[0] = 1;
        if (input_shape[1] == -1) input_shape[1] = 3;
        if (input_shape[2] == -1) input_shape[2] = 720;
        if (input_shape[3] == -1) input_shape[3] = 1280;
        const auto input_count = checked_rgb_nchw_element_count(input_shape);
        constexpr std::size_t max_test_elements = 16u * 1024u * 1024u;
        if (input_count > max_test_elements) throw std::runtime_error("Tensor grande demais para validação nesta interface.");
        std::vector<float> synthetic_input(input_count, 0.5f);
        QElapsedTimer timer;
        timer.start();
        const auto output = candidate->run(synthetic_input.data(), synthetic_input.size(), input_shape);
        const double elapsed_ms = static_cast<double>(timer.nsecsElapsed()) / 1000000.0;
        QString message = QStringLiteral("Modelo validado · %1 · %2 ms · entrada %3 · saída %4")
            .arg(QString::fromStdString(candidate->active_backend()))
            .arg(elapsed_ms, 0, 'f', 2).arg(shape_text(input_shape)).arg(shape_text(output.shape));
        if (!candidate->last_error().empty())
            message += QStringLiteral("\nAviso: %1").arg(QString::fromStdString(candidate->last_error()));
        model_engine_ = std::move(candidate);
        model_validated_ = true;
        model_status_ = message;
    } catch (const std::exception& error) {
        model_engine_.reset();
        model_validated_ = false;
        model_status_ = QStringLiteral("Falha na validação: %1").arg(QString::fromUtf8(error.what()));
    }
    emit modelStatusChanged();
}
void AppController::openDatasetFolder() {
    if (!QDir(dataset_path_).exists()) QDir().mkpath(dataset_path_);
    QDesktopServices::openUrl(QUrl::fromLocalFile(dataset_path_));
}
} // namespace aiu1
