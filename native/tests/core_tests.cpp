#include "aiu1/config.hpp"
#include "aiu1/frame_queue.hpp"
#include "aiu1/onnx_runtime.hpp"

#include <cassert>
#include <iostream>
#include <stdexcept>

int main() {
    using namespace aiu1;

    static_assert(kResolutionProfiles.size() == 3);
#if !defined(AIU1_HAS_ONNXRUNTIME)
    assert(!OnnxRuntimeEngine::is_compiled());
    assert(OnnxRuntimeEngine::available_providers().empty());
#endif
    static_assert(kPowerProfiles.size() == 5);
    assert(resolution_profile(ResolutionMode::Quality).input_width == 1280);
    assert(resolution_profile(ResolutionMode::Balanced).input_height == 540);
    assert(resolution_profile(ResolutionMode::Performance).input_width == 854);
    assert(power_profile(AiPower::Maximum).use_max_refinement);
    assert(power_profile(AiPower::Light).active_blocks == 2);

    bool rejected_zero_capacity = false;
    try {
        LatestFrameQueue<int> invalid(0);
    } catch (const std::invalid_argument&) {
        rejected_zero_capacity = true;
    }
    assert(rejected_zero_capacity);

    LatestFrameQueue<int> queue(2);
    assert(queue.push(1));
    assert(queue.push(2));
    assert(queue.push(3));
    assert(queue.size() == 2);
    assert(queue.dropped_frames() == 1);

    const auto first = queue.try_pop();
    const auto second = queue.try_pop();
    assert(first.has_value() && *first == 2);
    assert(second.has_value() && *second == 3);
    assert(!queue.try_pop().has_value());

    LatestFrameQueue<int> latest(3);
    assert(latest.push(10));
    assert(latest.push(11));
    assert(latest.push(12));
    const auto newest = latest.try_pop_latest();
    assert(newest.has_value() && *newest == 12);
    assert(latest.dropped_frames() == 2);

    assert(queue.push(4));
    queue.close();
    assert(queue.is_closed());
    assert(!queue.push(5));
    const auto last = queue.wait_pop();
    assert(last.has_value() && *last == 4);
    assert(!queue.wait_pop().has_value());

    std::cout << "AIU1 native core tests passed.\n";
    return 0;
}
