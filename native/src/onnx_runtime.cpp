#include "aiu1/onnx_runtime.hpp"
#include "aiu1/tensor_contract.hpp"
#include <stdexcept>
#include <utility>
#if defined(AIU1_HAS_ONNXRUNTIME)
#include <onnxruntime_cxx_api.h>
extern "C" OrtStatus* ORT_API_CALL OrtSessionOptionsAppendExecutionProvider_DML(
    OrtSessionOptions* options, int device_id);
#endif
namespace aiu1 {
#if defined(AIU1_HAS_ONNXRUNTIME)
class OnnxRuntimeEngine::RuntimeState final {
public:
    RuntimeState() : environment(ORT_LOGGING_LEVEL_WARNING, "AIU1") {}
    Ort::Env environment;
    std::unique_ptr<Ort::Session> session;
    OnnxModelInfo model;
};
#endif
OnnxRuntimeEngine::OnnxRuntimeEngine() = default;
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
    std::lock_guard lock(run_mutex_);
    return runtime_ != nullptr && runtime_->session != nullptr;
#else
    return false;
#endif
}
const std::string& OnnxRuntimeEngine::active_backend() const noexcept { return active_backend_; }
const std::string& OnnxRuntimeEngine::last_error() const noexcept { return last_error_; }
std::optional<OnnxModelInfo> OnnxRuntimeEngine::model_info() const {
#if defined(AIU1_HAS_ONNXRUNTIME)
    std::lock_guard lock(run_mutex_);
    if (runtime_ == nullptr || runtime_->session == nullptr) return std::nullopt;
    return runtime_->model;
#else
    return std::nullopt;
#endif
}
void OnnxRuntimeEngine::load(const std::wstring& model_path, std::optional<int> directml_adapter) {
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
    throw std::runtime_error("AIU1 was built without ONNX Runtime. Configure AIU1_ORT_ROOT.");
#endif
}
void OnnxRuntimeEngine::load_session(const std::wstring& model_path, std::optional<int> dml_adapter) {
#if defined(AIU1_HAS_ONNXRUNTIME)
    auto candidate = std::make_unique<RuntimeState>();
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (dml_adapter.has_value()) {
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.DisableMemPattern();
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(options, *dml_adapter));
    }
    candidate->session = std::make_unique<Ort::Session>(candidate->environment, model_path.c_str(), options);
    if (candidate->session->GetInputCount() != 1 || candidate->session->GetOutputCount() < 1)
        throw std::runtime_error("AIU1 models require exactly one input and at least one output.");
    auto input_info = candidate->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
    auto output_info = candidate->session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
    if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("AIU1 ONNX input and output tensors must be FP32.");
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name = candidate->session->GetInputNameAllocated(0, allocator);
    auto output_name = candidate->session->GetOutputNameAllocated(0, allocator);
    candidate->model.input_name = input_name.get();
    candidate->model.output_name = output_name.get();
    candidate->model.input_shape = input_info.GetShape();
    candidate->model.output_shape = output_info.GetShape();
    validate_model_rgb_nchw_shape(candidate->model.input_shape, "ONNX input");
    validate_model_rgb_nchw_shape(candidate->model.output_shape, "ONNX output");
    runtime_ = std::move(candidate);
#else
    (void)model_path;
    (void)dml_adapter;
    throw std::runtime_error("ONNX Runtime was not included in this build.");
#endif
}
TensorResult OnnxRuntimeEngine::run(const float* input, std::size_t input_value_count,
    const std::vector<std::int64_t>& input_shape) {
#if defined(AIU1_HAS_ONNXRUNTIME)
    std::lock_guard lock(run_mutex_);
    if (runtime_ == nullptr || runtime_->session == nullptr)
        throw std::logic_error("ONNX Runtime model is not loaded.");
    if (input == nullptr) throw std::invalid_argument("Input pointer is required.");
    const auto expected_count = checked_rgb_nchw_element_count(input_shape);
    if (expected_count != input_value_count)
        throw std::invalid_argument("Input buffer size does not match tensor shape.");
    validate_runtime_shape_matches_model(runtime_->model.input_shape, input_shape, "ONNX input");
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input_tensor = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(input),
        input_value_count, input_shape.data(), input_shape.size());
    const char* input_names[] = {runtime_->model.input_name.c_str()};
    const char* output_names[] = {runtime_->model.output_name.c_str()};
    auto outputs = runtime_->session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor,
        1, output_names, 1);
    if (outputs.empty() || !outputs.front().IsTensor())
        throw std::runtime_error("ONNX Runtime returned no tensor output.");
    auto output_info = outputs.front().GetTensorTypeAndShapeInfo();
    if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("AIU1 expects FP32 ONNX output tensors.");
    TensorResult result;
    result.shape = output_info.GetShape();
    validate_runtime_shape_matches_model(runtime_->model.output_shape, result.shape, "ONNX output");
    const auto output_count = checked_rgb_nchw_element_count(result.shape);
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
