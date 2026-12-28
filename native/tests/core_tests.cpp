#include "aiu1/config.hpp"
#include "aiu1/frame_queue.hpp"
#include "aiu1/onnx_runtime.hpp"
#include "aiu1/tensor_contract.hpp"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>
int main() {
    using namespace aiu1;
    static_assert(kResolutionProfiles.size() == 3);
#if defined(AIU1_HAS_ONNXRUNTIME)
    assert(OnnxRuntimeEngine::is_compiled());
    const auto providers = OnnxRuntimeEngine::available_providers();
    assert(!providers.empty());
    assert(!OnnxRuntimeEngine{}.model_info().has_value());
#else
    assert(!OnnxRuntimeEngine::is_compiled());
    assert(OnnxRuntimeEngine::available_providers().empty());
    assert(!OnnxRuntimeEngine{}.model_info().has_value());
#endif
    static_assert(kPowerProfiles.size() == 5);
    assert(resolution_profile(ResolutionMode::Quality).input_width == 1280);
    assert(resolution_profile(ResolutionMode::Balanced).input_height == 540);
    assert(resolution_profile(ResolutionMode::Performance).input_width == 854);
    assert(power_profile(AiPower::Maximum).use_max_refinement);
    assert(power_profile(AiPower::Light).active_blocks == 2);
    const std::vector<std::int64_t> fixed{1, 3, 720, 1280};
    const std::vector<std::int64_t> dynamic{1, 3, -1, -1};
    validate_model_rgb_nchw_shape(fixed, "fixture");
    validate_model_rgb_nchw_shape(dynamic, "dynamic fixture");
    assert(checked_rgb_nchw_element_count(fixed) == 3u * 720u * 1280u);
    validate_runtime_shape_matches_model(dynamic, fixed, "dynamic fixture");
    bool rejected = false;
    try { validate_model_rgb_nchw_shape({1, 3, 720}, "bad rank"); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { validate_model_rgb_nchw_shape({1, 4, 720, 1280}, "bad channels"); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { validate_runtime_shape_matches_model(fixed, {1, 3, 540, 960}, "fixed mismatch"); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { (void)checked_rgb_nchw_element_count({1, 3, 0, 1280}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { (void)checked_rgb_nchw_element_count({1, 3, 9223372036854775807LL, 9223372036854775807LL}); }
    catch (const std::overflow_error&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try { LatestFrameQueue<int> invalid(0); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    LatestFrameQueue<int> queue(2);
    assert(queue.push(1)); assert(queue.push(2)); assert(queue.push(3));
    assert(queue.size() == 2 && queue.dropped_frames() == 1);
    const auto first = queue.try_pop(); const auto second = queue.try_pop();
    assert(first && *first == 2); assert(second && *second == 3); assert(!queue.try_pop());
    LatestFrameQueue<int> latest(3);
    assert(latest.push(10)); assert(latest.push(11)); assert(latest.push(12));
    const auto newest = latest.try_pop_latest();
    assert(newest && *newest == 12 && latest.dropped_frames() == 2);
    assert(queue.push(4)); queue.close();
    assert(queue.is_closed() && !queue.push(5));
    const auto last = queue.wait_pop();
    assert(last && *last == 4 && !queue.wait_pop());
    std::cout << "AIU1 native core tests passed.\n";
    return 0;
}
