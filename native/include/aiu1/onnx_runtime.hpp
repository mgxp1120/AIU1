#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace aiu1 {

struct TensorResult final {
    std::vector<std::int64_t> shape;
    std::vector<float> values;
};

class OnnxRuntimeEngine final {
public:
    OnnxRuntimeEngine() = default;
    ~OnnxRuntimeEngine();

    OnnxRuntimeEngine(const OnnxRuntimeEngine&) = delete;
    OnnxRuntimeEngine& operator=(const OnnxRuntimeEngine&) = delete;

    // When a DirectML adapter is requested, the engine attempts DML first and
    // falls back to CPU if provider creation or model initialization fails.
    // Input/output tensor storage remains CPU-backed in this first version.
    void load(
        const std::wstring& model_path,
        std::optional<int> directml_adapter = std::nullopt);

    [[nodiscard]] TensorResult run(
        const float* input,
        std::size_t input_value_count,
        const std::vector<std::int64_t>& input_shape);

    [[nodiscard]] bool is_ready() const noexcept;
    [[nodiscard]] const std::string& active_backend() const noexcept;
    [[nodiscard]] const std::string& last_error() const noexcept;

    [[nodiscard]] static bool is_compiled() noexcept;
    [[nodiscard]] static std::vector<std::string> available_providers();

private:
    void load_session(const std::wstring& model_path, std::optional<int> dml_adapter);

#if defined(AIU1_HAS_ONNXRUNTIME)
    class RuntimeState;
    std::unique_ptr<RuntimeState> runtime_;
#endif

    mutable std::mutex run_mutex_;
    std::string active_backend_{"Unavailable"};
    std::string last_error_;
};

} // namespace aiu1
