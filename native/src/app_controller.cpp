#include "aiu1/app_controller.hpp"
#include "aiu1/config.hpp"
#include "aiu1/gpu_device.hpp"
#include "aiu1/graphics_capture_source.hpp"
#include "aiu1/overlay_presenter.hpp"
#include "aiu1/tensor_contract.hpp"
#include "aiu1/temporal_reconstructor.hpp"
#include "aiu1/window_catalog.hpp"
#include <QDesktopServices>
#include <QCoreApplication>
#include <QDirIterator>
#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QImage>
#include <QFile>
#include <QMetaObject>
#include <QStandardPaths>
#include <QUrl>
#include <exception>
#include <array>
#include <optional>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>
#include <chrono>
#include <cstring>
#include <thread>
#include <d3d11.h>
#include <wrl/client.h>
#include <winrt/base.h>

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

struct ReadbackFrame {
    QImage image;
    std::uint64_t sequence{0};
    double gpu_copy_latency_ms{0.0};
};

// D3D11 staging ring: CopyResource is queued on the GPU, then Map is attempted
// only after an EVENT query reports completion. This keeps the render thread
// from synchronously waiting for every GPU->CPU transfer.
class AsyncD3D11ReadbackQueue final {
public:
    bool submit(ID3D11Texture2D* source, std::uint64_t sequence) {
        if (!source) return false;
        D3D11_TEXTURE2D_DESC source_desc{};
        source->GetDesc(&source_desc);
        if (source_desc.Width == 0 || source_desc.Height == 0 ||
            source_desc.Width > 8192 || source_desc.Height > 8192 ||
            source_desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM ||
            source_desc.SampleDesc.Count != 1) {
            throw std::runtime_error("Formato ou dimensão da textura capturada não suportado (esperado BGRA8 sem MSAA).");
        }

        if (!device_) {
            source->GetDevice(device_.GetAddressOf());
            if (!device_) throw std::runtime_error("Não foi possível obter o device D3D11 da captura.");
            device_->GetImmediateContext(context_.GetAddressOf());
            if (!context_) throw std::runtime_error("Não foi possível obter o contexto imediato D3D11.");
        }

        for (std::size_t offset = 0; offset < slots_.size(); ++offset) {
            const std::size_t index = (next_slot_ + offset) % slots_.size();
            Slot& slot = slots_[index];
            if (slot.pending) continue;
            ensure_slot(slot, source_desc);
            context_->CopyResource(slot.staging.Get(), source);
            context_->End(slot.ready_query.Get());
            slot.sequence = sequence;
            slot.submitted_at = std::chrono::steady_clock::now();
            slot.pending = true;
            next_slot_ = (index + 1u) % slots_.size();
            return true;
        }

        ++dropped_submissions_;
        return false;
    }

    std::optional<ReadbackFrame> try_take_latest() {
        if (!context_) return std::nullopt;
        std::array<bool, 3> ready{};
        std::optional<std::size_t> latest_index;
        std::uint64_t latest_sequence = 0;

        for (std::size_t index = 0; index < slots_.size(); ++index) {
            Slot& slot = slots_[index];
            if (!slot.pending) continue;
            BOOL completed = FALSE;
            const HRESULT result = context_->GetData(
                slot.ready_query.Get(), &completed, sizeof(completed), 0);
            if (FAILED(result)) winrt::check_hresult(result);
            if (result != S_OK || completed == FALSE) continue;
            ready[index] = true;
            if (!latest_index || slot.sequence > latest_sequence) {
                latest_index = index;
                latest_sequence = slot.sequence;
            }
        }

        if (!latest_index) return std::nullopt;
        Slot& chosen = slots_[*latest_index];
        QImage image(static_cast<int>(chosen.desc.Width),
                     static_cast<int>(chosen.desc.Height), QImage::Format_ARGB32);
        if (image.isNull()) throw std::runtime_error("Falha ao alocar buffer de imagem lida da GPU.");

        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT map_result = context_->Map(
            chosen.staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
        if (FAILED(map_result)) winrt::check_hresult(map_result);
        const std::size_t row_bytes = static_cast<std::size_t>(chosen.desc.Width) * 4u;
        for (std::uint32_t y = 0; y < chosen.desc.Height; ++y) {
            std::memcpy(image.scanLine(static_cast<int>(y)),
                static_cast<const std::uint8_t*>(mapped.pData) +
                    static_cast<std::size_t>(y) * mapped.RowPitch,
                row_bytes);
        }
        context_->Unmap(chosen.staging.Get(), 0);

        // Ready but older frames are intentionally discarded: interactive
        // upscaling values freshness more than processing a backlog.
        for (std::size_t index = 0; index < slots_.size(); ++index) {
            if (ready[index]) slots_[index].pending = false;
        }
        const double gpu_copy_latency_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - chosen.submitted_at).count();
        return ReadbackFrame{std::move(image), latest_sequence, gpu_copy_latency_ms};
    }

    std::uint64_t dropped_submissions() const noexcept { return dropped_submissions_; }

private:
    struct Slot {
        Microsoft::WRL::ComPtr<ID3D11Texture2D> staging;
        Microsoft::WRL::ComPtr<ID3D11Query> ready_query;
        D3D11_TEXTURE2D_DESC desc{};
        std::uint64_t sequence{0};
        std::chrono::steady_clock::time_point submitted_at{};
        bool pending{false};
    };

    void ensure_slot(Slot& slot, const D3D11_TEXTURE2D_DESC& source_desc) {
        if (slot.staging && slot.ready_query &&
            slot.desc.Width == source_desc.Width &&
            slot.desc.Height == source_desc.Height &&
            slot.desc.Format == source_desc.Format) return;

        slot.staging.Reset();
        slot.ready_query.Reset();
        D3D11_TEXTURE2D_DESC staging_desc = source_desc;
        staging_desc.Usage = D3D11_USAGE_STAGING;
        staging_desc.BindFlags = 0;
        staging_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        staging_desc.MiscFlags = 0;
        winrt::check_hresult(device_->CreateTexture2D(
            &staging_desc, nullptr, slot.staging.GetAddressOf()));

        D3D11_QUERY_DESC query_desc{};
        query_desc.Query = D3D11_QUERY_EVENT;
        query_desc.MiscFlags = 0;
        winrt::check_hresult(device_->CreateQuery(
            &query_desc, slot.ready_query.GetAddressOf()));
        slot.desc = source_desc;
    }

    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    std::array<Slot, 3> slots_{};
    std::size_t next_slot_{0};
    std::uint64_t dropped_submissions_{0};
};

}

AppController::AppController(QObject* parent)
    : QObject(parent), dataset_path_(QDir::current().filePath(QStringLiteral("datasets/aiu1"))) {
    refreshDiagnostics();
    discoverAndValidateModel();
}
AppController::~AppController() { stopLiveProcessing(); }
QStringList AppController::resolutionModes() const {
    return {QStringLiteral("Qualidade"), QStringLiteral("Equilibrado"),
            QStringLiteral("Desempenho"), QStringLiteral("Ultra-desempenho")};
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
QString AppController::captureStatus() const { return capture_status_; }
QString AppController::modelStatus() const { return model_status_; }
bool AppController::modelValidated() const noexcept { return model_validated_; }
bool AppController::captureIntegrated() const noexcept { return OnnxRuntimeEngine::is_compiled(); }
bool AppController::liveRunning() const noexcept { return live_running_; }
int AppController::selectedTargetIndex() const { return selected_target_index_; }

void AppController::setSelectedResolution(const QString& value) {
    if (resolutionModes().contains(value) && selected_resolution_ != value) {
        selected_resolution_ = value;
        invalidate_model(QStringLiteral("Resolução alterada. Procurando automaticamente o modelo compatível..."));
        discoverAndValidateModel();
        emit settingsChanged();
    }
}
void AppController::setSelectedPower(const QString& value) {
    if (powerLevels().contains(value) && selected_power_ != value) {
        selected_power_ = value;
        invalidate_model(QStringLiteral("Potência alterada. Procurando automaticamente o modelo compatível..."));
        discoverAndValidateModel();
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
void AppController::setSelectedTargetIndex(int value) {
    if (value >= 0 && value < static_cast<int>(target_window_handles_.size()) && selected_target_index_ != value) {
        selected_target_index_ = value;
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

// Keep model selection aligned with the active profile without manual file browsing.
void AppController::discoverAndValidateModel() {
    if (!OnnxRuntimeEngine::is_compiled()) return;

    const QString expected_name = QStringLiteral("aiu1_%1_%2.onnx")
        .arg(selected_resolution_, selected_power_);
    QStringList roots{
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("models")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("models/baseline-experimental")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("models/experimental")),
        QDir(QDir::currentPath()).filePath(QStringLiteral("models")),
        QDir(QDir::currentPath()).filePath(QStringLiteral("models/baseline-experimental"))
    };
    roots.removeDuplicates();

    QString discovered_path;
    for (const QString& root : roots) {
        if (!QDir(root).exists()) continue;
        QDirIterator iterator(root, QStringList{QStringLiteral("*.onnx")},
                               QDir::Files, QDirIterator::Subdirectories);
        while (iterator.hasNext()) {
            const QString candidate = iterator.next();
            if (QFileInfo(candidate).fileName().compare(expected_name, Qt::CaseInsensitive) == 0) {
                discovered_path = QFileInfo(candidate).absoluteFilePath();
                break;
            }
        }
        if (!discovered_path.isEmpty()) break;
    }

    if (discovered_path.isEmpty()) {
        if (!model_path_.isEmpty()) {
            model_path_.clear();
            emit modelPathChanged();
        }
        model_engine_.reset();
        model_validated_ = false;
        model_status_ = QStringLiteral("Modelo %1 não encontrado. Coloque os modelos na pasta models e reinicie o AIU1, ou selecione um arquivo manualmente.")
            .arg(expected_name);
        emit modelStatusChanged();
        return;
    }

    if (model_path_ != discovered_path) {
        model_path_ = discovered_path;
        emit modelPathChanged();
    }
    validateModel();
}

void AppController::invalidate_model(const QString& reason) {
    if (live_running_) stopLiveProcessing();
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
    target_window_handles_.clear();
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
        const auto windows = enumerate_target_windows();
        for (const auto& window : windows) {
            target_window_handles_.push_back(reinterpret_cast<std::uintptr_t>(window.handle));
            const QString title = window.title.empty() ? QStringLiteral("(janela sem título)")
                                                        : QString::fromStdWString(window.title);
            target_windows_.push_back(QStringLiteral("%1 · %2×%3 · PID %4")
                .arg(title).arg(window.client_width).arg(window.client_height).arg(window.process_id));
        }
        if (target_windows_.isEmpty()) {
            target_windows_.push_back(QStringLiteral("Nenhuma janela candidata encontrada"));
            selected_target_index_ = 0;
        } else if (selected_target_index_ >= static_cast<int>(target_window_handles_.size())) {
            selected_target_index_ = 0;
        }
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
        const QString expected_name = QStringLiteral("aiu1_%1_%2")
            .arg(selected_resolution_, selected_power_);
        if (file_info.completeBaseName().compare(expected_name, Qt::CaseInsensitive) != 0) {
            throw std::runtime_error(
                QStringLiteral("O arquivo não corresponde ao perfil/potência atuais. Esperado: %1.onnx")
                    .arg(expected_name).toStdString());
        }
        auto candidate = std::make_unique<OnnxRuntimeEngine>();
        std::optional<int> adapter;
        bool cpu_fallback = false;
        if (selected_backend_ == QStringLiteral("DirectML") && !directml_adapter_ids_.empty()) {
            const auto safe_index = std::min(
                static_cast<std::size_t>(selected_adapter_index_), directml_adapter_ids_.size() - 1u);
            adapter = directml_adapter_ids_.at(safe_index);
        } else if (selected_backend_ == QStringLiteral("DirectML")) {
            cpu_fallback = true;
        }
        candidate->load(model_path_.toStdWString(), adapter);
        const auto info = candidate->model_info();
        if (!info.has_value()) throw std::runtime_error("O runtime não retornou metadados do grafo.");
        auto input_shape = info->input_shape;
        if (input_shape.size() != 4) throw std::runtime_error("O modelo não usa tensor NCHW de quatro dimensões.");
        if (input_shape[0] == -1) input_shape[0] = 1;
        if (input_shape[1] == -1) input_shape[1] = 3;
        const auto selected_profile = std::find_if(kResolutionProfiles.begin(), kResolutionProfiles.end(),
            [this](const ResolutionProfile& item) { return QString::fromWCharArray(item.name.data(), static_cast<qsizetype>(item.name.size())) == selected_resolution_; });
        if (selected_profile == kResolutionProfiles.end()) throw std::runtime_error("Perfil de resolução desconhecido.");
        const auto& profile = *selected_profile;
        if (input_shape[2] == -1) input_shape[2] = profile.input_height;
        if (input_shape[3] == -1) input_shape[3] = profile.input_width;
        if (input_shape[2] != profile.input_height || input_shape[3] != profile.input_width)
            throw std::runtime_error("A entrada ONNX não corresponde à resolução selecionada.");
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
        if (cpu_fallback)
            message += QStringLiteral("\nDirectML sem adaptador físico disponível; usando CPU automaticamente.");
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

        const auto selected_profile = std::find_if(kResolutionProfiles.begin(), kResolutionProfiles.end(),
            [this](const ResolutionProfile& item) { return QString::fromWCharArray(item.name.data(), static_cast<qsizetype>(item.name.size())) == selected_resolution_; });
        if (selected_profile == kResolutionProfiles.end()) throw std::runtime_error("Perfil de resolução desconhecido.");
        const int profile_width = static_cast<int>(selected_profile->input_width);
        const int profile_height = static_cast<int>(selected_profile->input_height);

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

void AppController::startLiveProcessing() {
    if (live_running_) return;
    if (live_thread_.joinable()) live_thread_.join();
    if (!OnnxRuntimeEngine::is_compiled() || !model_validated_ || !model_engine_ || !model_engine_->is_ready()) {
        capture_status_ = QStringLiteral("Valide um modelo ONNX antes de iniciar a captura ao vivo.");
        emit captureChanged();
        return;
    }
    if (target_window_handles_.empty() || selected_target_index_ < 0 ||
        selected_target_index_ >= static_cast<int>(target_window_handles_.size())) {
        capture_status_ = QStringLiteral("Atualize o diagnóstico e selecione uma janela de jogo válida.");
        emit captureChanged();
        return;
    }
    if (directml_adapter_ids_.empty() || selected_adapter_index_ < 0 ||
        selected_adapter_index_ >= static_cast<int>(directml_adapter_ids_.size())) {
        capture_status_ = QStringLiteral("Nenhum adaptador DXGI físico está disponível para capturar a janela.");
        emit captureChanged();
        return;
    }
    const QString expected_model = QStringLiteral("aiu1_%1_%2").arg(selected_resolution_, selected_power_);
    if (QFileInfo(model_path_).completeBaseName().compare(expected_model, Qt::CaseInsensitive) != 0) {
        capture_status_ = QStringLiteral("O ONNX não corresponde ao perfil/potência selecionados: %1.onnx").arg(expected_model);
        emit captureChanged();
        return;
    }

    const HWND target = reinterpret_cast<HWND>(target_window_handles_[static_cast<std::size_t>(selected_target_index_)]);
    const int dxgi_adapter = directml_adapter_ids_[static_cast<std::size_t>(selected_adapter_index_)];
    const bool use_directml = selected_backend_ == QStringLiteral("DirectML");
    const std::wstring model_path = model_path_.toStdWString();
    const auto selected_profile = std::find_if(kResolutionProfiles.begin(), kResolutionProfiles.end(),
        [this](const ResolutionProfile& item) { return QString::fromWCharArray(item.name.data(), static_cast<qsizetype>(item.name.size())) == selected_resolution_; });
    if (selected_profile == kResolutionProfiles.end()) {
        capture_status_ = QStringLiteral("Perfil de resolução desconhecido.");
        emit captureChanged();
        return;
    }
    const int input_width = static_cast<int>(selected_profile->input_width);
    const int input_height = static_cast<int>(selected_profile->input_height);

    live_stop_.store(false);
    live_running_ = true;
    capture_status_ = QStringLiteral("Inicializando captura e runtime…");
    preview_status_ = QStringLiteral("Aguardando o primeiro frame capturado.");
    emit captureChanged();
    emit previewChanged();

    live_thread_ = std::thread([this, target, dxgi_adapter, use_directml, model_path,
                                input_width, input_height]() {
        QString final_status = QStringLiteral("Processamento ao vivo encerrado.");
        bool apartment_initialized = false;
        try {
            winrt::init_apartment(winrt::apartment_type::multi_threaded);
            apartment_initialized = true;

            OnnxRuntimeEngine engine;
            engine.load(model_path, use_directml ? std::optional<int>(dxgi_adapter) : std::nullopt);
            const auto model = engine.model_info();
            if (!model.has_value()) throw std::runtime_error("O modelo ONNX não forneceu metadados.");
            auto input_shape = model->input_shape;
            if (input_shape[0] == -1) input_shape[0] = 1;
            if (input_shape[1] == -1) input_shape[1] = 3;
            if (input_shape[2] == -1) input_shape[2] = input_height;
            if (input_shape[3] == -1) input_shape[3] = input_width;
            if (input_shape != std::vector<std::int64_t>{1, 3, input_height, input_width})
                throw std::runtime_error("A entrada do modelo não corresponde à resolução selecionada.");
            auto output_shape = model->output_shape;
            if (output_shape[0] == -1) output_shape[0] = 1;
            if (output_shape[1] == -1) output_shape[1] = 3;
            if (output_shape[2] == -1) output_shape[2] = 1080;
            if (output_shape[3] == -1) output_shape[3] = 1920;
            if (output_shape != std::vector<std::int64_t>{1, 3, 1080, 1920})
                throw std::runtime_error("A saída do modelo não é 1920×1080 RGB.");

            GraphicsCaptureSource capture;
            OverlayPresenter overlay;
            capture.start(target, static_cast<std::uint32_t>(dxgi_adapter));
            AsyncD3D11ReadbackQueue readback;
            const std::size_t input_plane = static_cast<std::size_t>(input_width) * input_height;
            std::vector<float> input(input_plane * 3u);
            TemporalReconstructor temporal;
            std::uint64_t processed = 0;
            std::uint64_t last_sequence = 0;
            // Per-stage CPU timings over one-second windows (not GPU timestamps).
            std::array<double, 7> stage_sum_ms{};
            std::array<double, 7> stage_max_ms{};
            auto report_time = std::chrono::steady_clock::now();
            auto last_preview_time = report_time;
            const QString cache_root = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
            if (cache_root.isEmpty()) throw std::runtime_error("Pasta de cache indisponível.");
            const QString live_dir = QDir(cache_root).filePath(QStringLiteral("live"));
            if (!QDir().mkpath(live_dir)) throw std::runtime_error("Não foi possível criar a pasta de frames ao vivo.");

            QMetaObject::invokeMethod(this, [this, backend = QString::fromStdString(engine.active_backend())]() {
                capture_status_ = QStringLiteral("Capturando · inferência %1 · saída exibida nesta janela (não substitui a tela do jogo).").arg(backend);
                emit captureChanged();
            }, Qt::QueuedConnection);

            while (!live_stop_.load()) {
                const auto capture_stage_start = std::chrono::steady_clock::now();
                auto captured = capture.try_get_latest();
                if (captured.has_value() && captured->sequence != last_sequence) {
                    last_sequence = captured->sequence;
                    if (captured->texture) readback.submit(captured->texture.Get(), captured->sequence);
                }
                const double capture_stage_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - capture_stage_start).count();

                const auto readback_stage_start = std::chrono::steady_clock::now();
                auto readback_frame = readback.try_take_latest();
                if (!readback_frame.has_value()) {
                    if (!capture.is_running() && capture.last_error() != 0)
                        throw std::runtime_error("Windows Graphics Capture encerrou com HRESULT " +
                            std::to_string(capture.last_error()));
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                const double readback_stage_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - readback_stage_start).count();
                const double gpu_copy_latency_ms = readback_frame->gpu_copy_latency_ms;
                const auto preprocess_stage_start = std::chrono::steady_clock::now();
                QImage bgra = std::move(readback_frame->image);

                QImage prepared = bgra.convertToFormat(QImage::Format_RGB888)
                    .scaled(input_width, input_height, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
                for (int y = 0; y < input_height; ++y) {
                    const auto* row = prepared.constScanLine(y);
                    for (int x = 0; x < input_width; ++x) {
                        const std::size_t pixel = static_cast<std::size_t>(y) * input_width + x;
                        const std::size_t offset = static_cast<std::size_t>(x) * 3u;
                        input[pixel] = static_cast<float>(row[offset]) / 255.0f;
                        input[input_plane + pixel] = static_cast<float>(row[offset + 1u]) / 255.0f;
                        input[input_plane * 2u + pixel] = static_cast<float>(row[offset + 2u]) / 255.0f;
                    }
                }

                const double preprocess_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - preprocess_stage_start).count();
                QElapsedTimer inference_timer;
                inference_timer.start();
                auto output = engine.run(input.data(), input.size(), input_shape);
                const double inference_ms = static_cast<double>(inference_timer.nsecsElapsed()) / 1'000'000.0;
                if (output.shape != std::vector<std::int64_t>{1, 3, 1080, 1920} ||
                    output.values.size() != 3u * 1920u * 1080u)
                    throw std::runtime_error("O modelo retornou dimensões inesperadas; saída 1920×1080 obrigatória.");

                const auto temporal_start = std::chrono::steady_clock::now();
                const auto temporal_stats = temporal.process(
                    input.data(), input_width, input_height, output.values, 1920, 1080);
                const double temporal_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - temporal_start).count();

                ++processed;
                constexpr int out_width = 1920;
                constexpr int out_height = 1080;
                constexpr std::size_t output_plane = static_cast<std::size_t>(out_width) * out_height;

                // The overlay consumes the model's NCHW tensor directly. Build
                // a QImage only for the slow diagnostic preview, not per frame.
                const auto overlay_stage_start = std::chrono::steady_clock::now();
                overlay.present(target, output.values.data(), out_width, out_height);
                const double overlay_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - overlay_stage_start).count();

                const std::array<double, 7> frame_stages{
                    capture_stage_ms, gpu_copy_latency_ms, readback_stage_ms,
                    preprocess_ms, inference_ms, temporal_ms, overlay_ms
                };
                for (std::size_t stage = 0; stage < frame_stages.size(); ++stage) {
                    stage_sum_ms[stage] += frame_stages[stage];
                    stage_max_ms[stage] = std::max(stage_max_ms[stage], frame_stages[stage]);
                }
                const auto now = std::chrono::steady_clock::now();
                if (now - last_preview_time >= std::chrono::milliseconds(500)) {
                    QImage rendered(out_width, out_height, QImage::Format_ARGB32_Premultiplied);
                    if (rendered.isNull()) throw std::runtime_error("Falha ao alocar a prévia reconstruída.");
                    for (int y = 0; y < out_height; ++y) {
                        auto* row = reinterpret_cast<QRgb*>(rendered.scanLine(y));
                        for (int x = 0; x < out_width; ++x) {
                            const std::size_t pixel = static_cast<std::size_t>(y) * out_width + x;
                            const auto to_byte = [](float value) -> int {
                                if (!std::isfinite(value)) value = 0.0f;
                                return static_cast<int>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
                            };
                            row[x] = qRgba(to_byte(output.values[pixel]),
                                to_byte(output.values[output_plane + pixel]),
                                to_byte(output.values[output_plane * 2u + pixel]), 255);
                        }
                    }
                    const QString preview_root = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
                    if (!preview_root.isEmpty()) {
                        const QString preview_dir = QDir(preview_root).filePath(QStringLiteral("live"));
                        if (QDir().mkpath(preview_dir)) {
                            const QString output_path = QDir(preview_dir).filePath(QStringLiteral("latest.jpg"));
                            rendered.save(output_path, "JPG", 82);
                            const QString image_url = QUrl::fromLocalFile(output_path).toString();
                            const QString frame_status = QStringLiteral("Frame %1 · %2 · IA %3 ms · temporal %4 · confiança %5% · movimento %6/%7 px · overlay 1920×1080")
                                .arg(processed).arg(QString::fromStdString(engine.active_backend()))
                                .arg(inference_ms, 0, 'f', 1)
                                .arg(temporal_stats.scene_cut ? QStringLiteral("corte de cena") :
                                     (temporal_stats.history_used ? QStringLiteral("ativo") : QStringLiteral("aquecendo")))
                                .arg(temporal_stats.mean_confidence * 100.0, 0, 'f', 0)
                                .arg(temporal_stats.mean_motion_x_pixels, 0, 'f', 1)
                                .arg(temporal_stats.mean_motion_y_pixels, 0, 'f', 1);
                            QMetaObject::invokeMethod(this, [this, image_url, frame_status]() {
                                preview_image_url_ = image_url;
                                preview_status_ = frame_status;
                                emit previewChanged();
                            }, Qt::QueuedConnection);
                        }
                    }
                    last_preview_time = now;
                }

                if (now - report_time >= std::chrono::seconds(1)) {
                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - report_time).count();
                    const double fps = elapsed_ms > 0
                        ? static_cast<double>(processed) * 1000.0 / static_cast<double>(elapsed_ms) : 0.0;
                    const double samples = static_cast<double>(std::max<std::uint64_t>(processed, 1));
                    const auto avg = [&](std::size_t stage) { return stage_sum_ms[stage] / samples; };
                    const QString status = QStringLiteral(
                        "Capturando · %1 FPS · média ms [captura %2 | fila GPU %3 | leitura CPU %4 | preparo %5 | IA %6 | temporal %7 | overlay %8] · picos IA/temporal/overlay %9/%10/%11 ms · descartes %12/%13 · %14")
                        .arg(fps, 0, 'f', 1)
                        .arg(avg(0), 0, 'f', 2).arg(avg(1), 0, 'f', 2)
                        .arg(avg(2), 0, 'f', 2).arg(avg(3), 0, 'f', 2)
                        .arg(avg(4), 0, 'f', 2).arg(avg(5), 0, 'f', 2)
                        .arg(avg(6), 0, 'f', 2)
                        .arg(stage_max_ms[4], 0, 'f', 2).arg(stage_max_ms[5], 0, 'f', 2)
                        .arg(stage_max_ms[6], 0, 'f', 2)
                        .arg(capture.dropped_frames()).arg(readback.dropped_submissions())
                        .arg(QString::fromStdString(engine.active_backend()));
                    QMetaObject::invokeMethod(this, [this, status]() {
                        capture_status_ = status;
                        emit captureChanged();
                    }, Qt::QueuedConnection);
                    processed = 0;
                    stage_sum_ms.fill(0.0);
                    stage_max_ms.fill(0.0);
                    report_time = now;
                }
            }
            overlay.hide();
            capture.stop();
            final_status = QStringLiteral("Overlay e processamento ao vivo interrompidos.");
        } catch (const std::exception& error) {
            final_status = QStringLiteral("Falha no processamento ao vivo: %1").arg(QString::fromUtf8(error.what()));
        } catch (...) {
            final_status = QStringLiteral("Falha desconhecida no processamento ao vivo.");
        }
        if (apartment_initialized) winrt::uninit_apartment();
        QMetaObject::invokeMethod(this, [this, final_status]() {
            live_running_ = false;
            capture_status_ = final_status;
            emit captureChanged();
        }, Qt::QueuedConnection);
    });
}

void AppController::stopLiveProcessing() {
    if (!live_running_ && !live_thread_.joinable()) return;
    live_stop_.store(true);
    if (live_thread_.joinable() && live_thread_.get_id() != std::this_thread::get_id())
        live_thread_.join();
    live_running_ = false;
    capture_status_ = QStringLiteral("Processamento ao vivo interrompido.");
    emit captureChanged();
}

} // namespace aiu1
