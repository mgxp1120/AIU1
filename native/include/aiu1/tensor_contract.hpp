#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace aiu1 {
inline void validate_model_rgb_nchw_shape(const std::vector<std::int64_t>& shape, const std::string& name) {
    if (shape.size() != 4) throw std::invalid_argument(name + " must be rank-4 NCHW.");
    if (shape[0] != 1 && shape[0] != -1) throw std::invalid_argument(name + " batch must be 1 or dynamic.");
    if (shape[1] != 3 && shape[1] != -1) throw std::invalid_argument(name + " channels must be RGB (3) or dynamic.");
    for (const auto dimension : shape) {
        if (dimension == 0 || dimension < -1) throw std::invalid_argument(name + " has an invalid ONNX dimension.");
    }
}
inline std::size_t checked_rgb_nchw_element_count(const std::vector<std::int64_t>& shape) {
    if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0)
        throw std::invalid_argument("Runtime tensor must have shape [1, 3, H, W].");
    std::size_t count = 1;
    for (const auto dimension : shape) {
        const auto value = static_cast<std::uint64_t>(dimension);
        if (value > std::numeric_limits<std::size_t>::max() / count)
            throw std::overflow_error("Tensor element count overflow.");
        count *= static_cast<std::size_t>(value);
    }
    return count;
}
inline void validate_runtime_shape_matches_model(
    const std::vector<std::int64_t>& model_shape,
    const std::vector<std::int64_t>& runtime_shape,
    const std::string& name) {
    if (model_shape.size() != runtime_shape.size())
        throw std::invalid_argument(name + " rank does not match the ONNX model.");
    for (std::size_t i = 0; i < model_shape.size(); ++i) {
        if (model_shape[i] > 0 && model_shape[i] != runtime_shape[i])
            throw std::invalid_argument(name + " dimension " + std::to_string(i) +
                " does not match the static ONNX model shape.");
    }
}
} // namespace aiu1
