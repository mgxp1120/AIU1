#include "aiu1/onnx_runtime.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

#if defined(AIU1_HAS_ONNXRUNTIME)
#include <onnxruntime_cxx_api.h>

// DirectML EP C factory is exported by the DirectML-enabled ONNX Runtime
// distribution. This legacy export is kept for the Win10 compatibility path;
// newer Windows 11 deployments will be able to use Windows ML's EP catalog.
extern "C" OrtStatus* ORT_API_CALL OrtSessionOptionsAppendExecutionProvider_DML(
    OrtSessionOptions* options,
    int device_id);
#endif

namespace aiu1 {

#if defined(AIU1_HAS_ONNXRUNTIME)
class OnnxRuntimeEngine::RuntimeState final {
public:
    RuntimeState()
        : environment(ORT_LOGGING_LEVEL_WARNING, "AIU1") {}

    Ort::Env environment;
    std::unique_ptr<Ort::Session> session;
    std::string input_name;
    std::string output_name;
};
#endif

OnnxRuntimeEngine::~OnnxRuntimeEngine() = default;

bool OnnxRuntimeEngine::is_compiled() noexcept {
#if defined(AIU1_HAS_ONNXRUNTIME)
    return true;
#else
    return false;
#endif
}

std::vector<std::string> OnnxRuntimeEngine::available_providers() {
#if defined(AIU1_HAS_ONNXRUNTIME)
    return Ort::GetAvailableProviders();
#else
    return {};
#endif
}

bool OnnxRuntimeEngine::is_ready() const noexcept {
#if defined(AIU1_HAS_ONNXRUNTIME)
    return runtime_ != nullptr && runtime_->session != nullptr;
#else
    return false;
#endif
}

const std::string& OnnxRuntimeEngine::active_backend() const noexcept {
    return active_backend_;
}

const std::string& OnnxRuntimeEngine::last_error() const noexcept {
    return last_error_;
}

void OnnxRuntimeEngine::load(
    const std::wstring& model_path,
    std::optional<int> directml_adapter) {
#if defined(AIU1_HAS_ONNXRUNTIME)
    std::lock_guard lock(run_mutex_);
    runtime_.reset();
    active_backend_ = "Unavailable";
    last_error_.clear();

    if (directml_adapter.has_value()) {
        try {
            load_session(model_path, directml_adapter);
            active_backend_ = "DirectML (host/device copy)";
            return;
        } catch (const std::exception& error) {
            last_error_ = std::string("DirectML indisponível; fallback CPU: ") + error.what();
        }
    }

    load_session(model_path, std::nullopt);
    active_backend_ = "CPU";
#else
    (void)model_path;
    (void)directml_adapter;
    throw std::runtime_error(
        "AIU1 was built without ONNX Runtime. Configure AIU1_ORT_ROOT with the "
        "Microsoft.ML.OnnxRuntime.DirectML native package.");
#endif
}

void OnnxRuntimeEngine::load_session(
    const std::wstring& model_path,
    std::optional<int> dml_adapter) {
#if defined(AIU1_HAS_ONNXRUNTIME)
    auto candidate = std::make_unique<RuntimeState>();
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (dml_adapter.has_value()) {
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.DisableMemPattern();
        Ort::ThrowOnError(
            OrtSessionOptionsAppendExecutionProvider_DML(options, *dml_adapter));
    }

    candidate->session = std::make_unique<Ort::Session>(
        candidate->environment, model_path.c_str(), options);

    if (candidate->session->GetInputCount() != 1 ||
        candidate->session->GetOutputCount() < 1) {
        throw std::runtime_error(
            "AIU1 ONNX models must have exactly one input and at least one output.");
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = candidate->session->GetInputNameAllocated(0, allocator);
    auto output_name = candidate->session->GetOutputNameAllocated(0, allocator);
    candidate->input_name = input_name.get();
    candidate->output_name = output_name.get();
    runtime_ = std::move(candidate);
#else
    (void)model_path;
    (void)dml_adapter;
    throw std::runtime_error("ONNX Runtime was not included in this build.");
#endif
}

TensorResult OnnxRuntimeEngine::run(
    const float* input,
    std::size_t input_value_count,
    const std::vector<std::int64_t>& input_shape) {
#if defined(AIU1_HAS_ONNXRUNTIME)
    std::lock_guard lock(run_mutex_);
    if (!is_ready()) {
        throw std::logic_error("ONNX Runtime model is not loaded.");
    }
    if (input == nullptr || input_shape.empty()) {
        throw std::invalid_argument("Input pointer and tensor shape are required.");
    }

    std::size_t expected_count = 1;
    for (const auto dimension : input_shape) {
        if (dimension <= 0) {
            throw std::invalid_argument("Tensor dimensions must be positive.");
        }
        const auto value = static_cast<std::uint64_t>(dimension);
        if (value > std::numeric_limits<std::size_t>::max() / expected_count) {
            throw std::overflow_error("Tensor element count overflow.");
        }
        expected_count *= static_cast<std::size_t>(value);
    }
    if (expected_count != input_value_count) {
        throw std::invalid_argument("Input buffer size does not match tensor shape.");
    }

    const auto memory = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);
    auto input_tensor = Ort::Value::CreateTensor<float>(
        memory,
        const_cast<float*>(input),
        input_value_count,
        input_shape.data(),
        input_shape.size());

    const char* input_names[] = {runtime_->input_name.c_str()};
    const char* output_names[] = {runtime_->output_name.c_str()};
    auto outputs = runtime_->session->Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1);
    if (outputs.empty() || !outputs.front().IsTensor()) {
        throw std::runtime_error("ONNX Runtime returned no tensor output.");
    }

    auto output_info = outputs.front().GetTensorTypeAndShapeInfo();
    if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("AIU1 currently expects FP32 ONNX output tensors.");
    }
    TensorResult result;
    result.shape = output_info.GetShape();
    const auto output_count = output_info.GetElementCount();
    const float* values = outputs.front().GetTensorData<float>();
    result.values.assign(values, values + output_count);
    return result;
#else
    (void)input;
    (void)input_value_count;
    (void)input_shape;
    throw std::runtime_error("ONNX Runtime was not included in this build.");
#endif
}

} // namespace aiu1
