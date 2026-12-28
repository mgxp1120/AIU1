#include "aiu1/config.hpp"
#include "aiu1/frame_queue.hpp"
#include "aiu1/onnx_runtime.hpp"
#include "aiu1/tensor_contract.hpp"
#include "aiu1/temporal_reconstructor.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
int main() {
    using namespace aiu1;
    static_assert(kResolutionProfiles.size() == 4);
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
    assert(resolution_profile(ResolutionMode::Performance).input_width == 854);\n    assert(resolution_profile(ResolutionMode::UltraPerformance).input_width == 640);\n    assert(resolution_profile(ResolutionMode::UltraPerformance).input_height == 360);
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
    {
        constexpr int iw = 32, ih = 24, ow = 64, oh = 48;
        const std::size_t ip = static_cast<std::size_t>(iw) * ih;
        const std::size_t op = static_cast<std::size_t>(ow) * oh;
        std::vector<float> frame(ip * 3u, 0.0f);
        for (int y = 0; y < ih; ++y) for (int x = 0; x < iw; ++x) {
            const auto p = static_cast<std::size_t>(y) * iw + x;
            const float value = ((x / 4 + y / 4) % 2) ? 0.8f : 0.2f;
            frame[p] = frame[ip + p] = frame[ip * 2u + p] = value;
        }
        std::vector<float> first_output(op * 3u, 0.4f);
        TemporalReconstructor temporal;
        const auto first = temporal.process(frame.data(), iw, ih, first_output, ow, oh);
        assert(!first.history_used);
        std::vector<float> next(op * 3u, 0.6f);
        const auto stable = temporal.process(frame.data(), iw, ih, next, ow, oh);
        assert(stable.history_used);
        assert(stable.mean_confidence > 0.5);
        assert(next[op / 2] < 0.6f);
        std::fill(frame.begin(), frame.end(), 1.0f);
        std::vector<float> cut(op * 3u, 0.9f);
        const auto changed = temporal.process(frame.data(), iw, ih, cut, ow, oh);
        assert(changed.scene_cut);
        assert(!changed.history_used);
        assert(cut[op / 2] == 0.9f);
        temporal.reset();

        constexpr int mw = 160, mh = 90, mo = 160;
        const std::size_t mp = static_cast<std::size_t>(mw) * mh;
        std::vector<float> base(mp * 3u, 0.0f), shifted(mp * 3u, 0.0f);
        for (int y = 0; y < mh; ++y) for (int x = 0; x < mw; ++x) {
            const auto p = static_cast<std::size_t>(y) * mw + x;
            const float v = static_cast<float>((x * 37 + y * 73 + x * y * 11) % 251) / 250.0f;
            base[p] = base[mp + p] = base[mp * 2u + p] = v;
            if (x >= 2 && y >= 1) {
                const auto q = static_cast<std::size_t>(y) * mw + x;
                const auto source = static_cast<std::size_t>(y - 1) * mw + (x - 2);
                for (int channel = 0; channel < 3; ++channel)
                    shifted[static_cast<std::size_t>(channel) * mp + q] =
                        base[static_cast<std::size_t>(channel) * mp + source];
            }
        }
        TemporalReconstructor motion_tracker;
        std::vector<float> first_motion(static_cast<std::size_t>(mo) * mh * 3u, 0.3f);
        motion_tracker.process(base.data(), mw, mh, first_motion, mo, mh);
        std::vector<float> second_motion(first_motion.size(), 0.4f);
        const auto motion_stats = motion_tracker.process(shifted.data(), mw, mh, second_motion, mo, mh);
        assert(!motion_stats.scene_cut);
        assert(motion_stats.mean_motion_x_pixels < -0.5);
        assert(motion_stats.mean_motion_y_pixels < -0.2);

        std::vector<float> flat(mp * 3u, 0.5f);
        TemporalReconstructor flat_tracker;
        std::vector<float> flat_output(static_cast<std::size_t>(mo) * mh * 3u, 0.2f);
        flat_tracker.process(flat.data(), mw, mh, flat_output, mo, mh);
        std::vector<float> flat_next(flat_output.size(), 0.3f);
        const auto flat_stats = flat_tracker.process(flat.data(), mw, mh, flat_next, mo, mh);
        assert(!flat_stats.scene_cut);
        assert(std::abs(flat_stats.mean_motion_x_pixels) < 0.1);
        assert(std::abs(flat_stats.mean_motion_y_pixels) < 0.1);
        temporal.reset();
    }
    std::cout << "AIU1 native core tests passed.\n";
    return 0;
}
