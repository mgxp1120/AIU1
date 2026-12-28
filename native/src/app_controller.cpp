#include "aiu1/app_controller.hpp"
#include "aiu1/config.hpp"
#include "aiu1/gpu_device.hpp"
#include "aiu1/tensor_contract.hpp"
#include "aiu1/window_catalog.hpp"
#include <QDesktopServices>
#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QImage>
#include <QStandardPaths>
#include <QUrl>
#include <exception>
#include <algorithm>
#include <cmath>
#include <stdexcept>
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
QString AppController::previewInputPath() const { return preview_input_path_; }
QString AppController::previewInputUrl() const {
    return preview_input_path_.isEmpty() ? QString() : QUrl::fromLocalFile(preview_input_path_).toString();
}
QString AppController::previewImageUrl() const { return preview_image_url_; }
QString AppController::previewStatus() const { return preview_status_; }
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
        invalidate_model(QStringLiteral("Resolução alterada. Selecione e valide o ONNX correspondente."));
        emit settingsChanged();
    }
}
void AppController::setSelectedPower(const QString& value) {
    if (powerLevels().contains(value) && selected_power_ != value) {
        selected_power_ = value;
        invalidate_model(QStringLiteral("Potência alterada. Selecione e valide o ONNX correspondente."));
        emit settingsChanged();
    }
}
void AppController::setSelectedBackend(const QString& value) {
    if (backendOptions().contains(value) && selected_backend_ != value) {
        selected_backend_ = value;
        invalidate_model(QStringLiteral("Backend alterado. Valide novamente o modelo para aplicar o novo runtime."));
        emit settingsChanged();
    }
}
void AppController::setSelectedAdapterIndex(int value) {
    if (value >= 0 && value < gpu_adapters_.size() && selected_adapter_index_ != value) {
        selected_adapter_index_ = value;
        invalidate_model(QStringLiteral("Adaptador gráfico alterado. Valide novamente o modelo."));
        emit settingsChanged();
    }
}
void AppController::setModelPath(const QString& value) {
    if (model_path_ == value) return;
    model_path_ = value;
    invalidate_model(QStringLiteral("Caminho alterado. Valide o novo arquivo ONNX."));
    emit modelPathChanged();
}
void AppController::setDatasetPath(const QString& value) {
    if (dataset_path_ == value) return;
    dataset_path_ = value;
    emit datasetPathChanged();
}

void AppController::invalidate_model(const QString& reason) {
    model_engine_.reset();
    model_validated_ = false;
    model_status_ = reason;
    preview_image_url_.clear();
    preview_status_ = QStringLiteral("Configuração alterada. Valide o ONNX e gere uma nova prévia.");
    emit modelStatusChanged();
    emit previewChanged();
}
void AppController::setPreviewInputPath(const QString& value) {
    if (preview_input_path_ == value) return;
    preview_input_path_ = value;
    preview_status_ = QStringLiteral("Imagem selecionada. Valide o modelo e gere a prévia.");
    emit previewChanged();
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

void AppController::runStillPreview() {
    if (!model_validated_ || !model_engine_ || !model_engine_->is_ready()) {
        preview_status_ = QStringLiteral("Valide primeiro um modelo ONNX.");
        emit previewChanged();
        return;
    }
    const QFileInfo source_info(preview_input_path_);
    if (preview_input_path_.trimmed().isEmpty() || !source_info.isFile()) {
        preview_status_ = QStringLiteral("Selecione uma imagem existente (PNG, JPG ou BMP).");
        emit previewChanged();
        return;
    }

    try {
        const QString expected_model = QStringLiteral("aiu1_%1_%2")
            .arg(selected_resolution_, selected_power_);
        const QString selected_model = QFileInfo(model_path_).completeBaseName();
        if (selected_model.compare(expected_model, Qt::CaseInsensitive) != 0) {
            throw std::runtime_error(
                QStringLiteral("O modelo deve corresponder ao perfil/potência atuais: %1.onnx")
                    .arg(expected_model).toStdString());
        }

        const auto info = model_engine_->model_info();
        if (!info.has_value() || info->input_shape.size() != 4) {
            throw std::runtime_error("O modelo não fornece um tensor de entrada NCHW válido.");
        }

        int profile_width = 1280;
        int profile_height = 720;
        if (selected_resolution_ == QStringLiteral("Equilibrado")) {
            profile_width = 960;
            profile_height = 540;
        } else if (selected_resolution_ == QStringLiteral("Desempenho")) {
            profile_width = 854;
            profile_height = 480;
        }

        auto input_shape = info->input_shape;
        if (input_shape[0] == -1) input_shape[0] = 1;
        if (input_shape[1] == -1) input_shape[1] = 3;
        if (input_shape[2] == -1) input_shape[2] = profile_height;
        if (input_shape[3] == -1) input_shape[3] = profile_width;
        if (input_shape[0] != 1 || input_shape[1] != 3 ||
            input_shape[2] != profile_height || input_shape[3] != profile_width) {
            throw std::runtime_error(
                "O ONNX selecionado não corresponde ao perfil de entrada escolhido. "
                "Selecione o arquivo exportado para esta resolução.");
        }

        QImage source_image(preview_input_path_);
        if (source_image.isNull()) {
            throw std::runtime_error("Não foi possível abrir a imagem selecionada.");
        }
        QImage prepared = source_image.convertToFormat(QImage::Format_RGB888)
            .scaled(profile_width, profile_height, Qt::KeepAspectRatioByExpanding,
                    Qt::SmoothTransformation);
        const int crop_x = (prepared.width() - profile_width) / 2;
        const int crop_y = (prepared.height() - profile_height) / 2;
        prepared = prepared.copy(crop_x, crop_y, profile_width, profile_height)
            .convertToFormat(QImage::Format_RGB888);

        const std::size_t plane_size =
            static_cast<std::size_t>(profile_width) * static_cast<std::size_t>(profile_height);
        std::vector<float> input(plane_size * 3u);
        for (int y = 0; y < profile_height; ++y) {
            const auto* row = prepared.constScanLine(y);
            for (int x = 0; x < profile_width; ++x) {
                const std::size_t pixel = static_cast<std::size_t>(y) *
                    static_cast<std::size_t>(profile_width) + static_cast<std::size_t>(x);
                const std::size_t offset = static_cast<std::size_t>(x) * 3u;
                input[pixel] = static_cast<float>(row[offset]) / 255.0f;
                input[plane_size + pixel] = static_cast<float>(row[offset + 1u]) / 255.0f;
                input[plane_size * 2u + pixel] = static_cast<float>(row[offset + 2u]) / 255.0f;
            }
        }

        QElapsedTimer timer;
        timer.start();
        const auto output = model_engine_->run(input.data(), input.size(), input_shape);
        const double elapsed_ms = static_cast<double>(timer.nsecsElapsed()) / 1'000'000.0;
        if (output.shape.size() != 4 || output.shape[0] != 1 || output.shape[1] != 3 ||
            output.shape[2] <= 0 || output.shape[3] <= 0) {
            throw std::runtime_error("O modelo retornou uma saída fora do formato RGB NCHW.");
        }
        const int output_height = static_cast<int>(output.shape[2]);
        const int output_width = static_cast<int>(output.shape[3]);
        const std::size_t output_plane =
            static_cast<std::size_t>(output_width) * static_cast<std::size_t>(output_height);
        if (output.values.size() != output_plane * 3u) {
            throw std::runtime_error("O tamanho do tensor de saída não corresponde às dimensões declaradas.");
        }

        QImage rendered(output_width, output_height, QImage::Format_RGB888);
        if (rendered.isNull()) throw std::runtime_error("Não foi possível alocar a imagem de saída.");
        for (int y = 0; y < output_height; ++y) {
            auto* row = rendered.scanLine(y);
            for (int x = 0; x < output_width; ++x) {
                const std::size_t pixel = static_cast<std::size_t>(y) *
                    static_cast<std::size_t>(output_width) + static_cast<std::size_t>(x);
                const auto to_byte = [](float value) -> uchar {
                    if (!std::isfinite(value)) value = 0.0f;
                    const float normalized = std::clamp(value, 0.0f, 1.0f);
                    return static_cast<uchar>(std::lround(normalized * 255.0f));
                };
                const std::size_t offset = static_cast<std::size_t>(x) * 3u;
                row[offset] = to_byte(output.values[pixel]);
                row[offset + 1u] = to_byte(output.values[output_plane + pixel]);
                row[offset + 2u] = to_byte(output.values[output_plane * 2u + pixel]);
            }
        }

        const QString cache_root = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
        if (cache_root.isEmpty()) throw std::runtime_error("O Windows não retornou uma pasta de cache para a prévia.");
        const QString preview_dir = QDir(cache_root).filePath(QStringLiteral("previews"));
        if (!QDir().mkpath(preview_dir)) throw std::runtime_error("Não foi possível criar a pasta da prévia.");
        const QString output_path = QDir(preview_dir).filePath(
            QStringLiteral("aiu1_preview_%1.png").arg(++preview_generation_));
        if (!rendered.save(output_path, "PNG")) {
            throw std::runtime_error("Não foi possível salvar a imagem reconstruída.");
        }

        preview_image_url_ = QUrl::fromLocalFile(output_path).toString();
        preview_status_ = QStringLiteral("Prévia concluída · %1 · %2 ms · %3×%4")
            .arg(QString::fromStdString(model_engine_->active_backend()))
            .arg(elapsed_ms, 0, 'f', 2)
            .arg(output_width)
            .arg(output_height);
    } catch (const std::exception& error) {
        preview_status_ = QStringLiteral("Falha na prévia: %1").arg(QString::fromUtf8(error.what()));
    }
    emit previewChanged();
}
} // namespace aiu1
