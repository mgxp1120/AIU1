#include "aiu1/temporal_reconstructor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace aiu1 {
namespace {
constexpr int kGridWidth = 160;
constexpr int kGridHeight = 90;
constexpr int kBlock = 4;
constexpr int kSearch = 4;
constexpr float kSceneCutThreshold = 0.115f;
constexpr float kMaxTemporalWeight = 0.22f;

float clamp01(float value) noexcept {
    return std::clamp(std::isfinite(value) ? value : 0.0f, 0.0f, 1.0f);
}
}

void TemporalReconstructor::reset() noexcept {
    previous_luma_.clear();
    previous_output_.clear();
    previous_input_width_ = previous_input_height_ = 0;
    previous_output_width_ = previous_output_height_ = 0;
}

TemporalStats TemporalReconstructor::process(
    const float* current_rgb_nchw, int input_width, int input_height,
    std::vector<float>& current_output_rgb_nchw, int output_width, int output_height) {
    if (!current_rgb_nchw || input_width < 16 || input_height < 16 ||
        output_width < 1 || output_height < 1)
        throw std::invalid_argument("Invalid temporal reconstruction dimensions.");
    const std::size_t input_plane = static_cast<std::size_t>(input_width) * input_height;
    const std::size_t output_plane = static_cast<std::size_t>(output_width) * output_height;
    if (current_output_rgb_nchw.size() != output_plane * 3u)
        throw std::invalid_argument("Temporal output must be planar RGB NCHW.");

    std::vector<float> luma(static_cast<std::size_t>(kGridWidth) * kGridHeight);
    for (int gy = 0; gy < kGridHeight; ++gy) {
        const int y = std::min(input_height - 1, (gy * input_height) / kGridHeight);
        for (int gx = 0; gx < kGridWidth; ++gx) {
            const int x = std::min(input_width - 1, (gx * input_width) / kGridWidth);
            const std::size_t p = static_cast<std::size_t>(y) * input_width + x;
            luma[static_cast<std::size_t>(gy) * kGridWidth + gx] =
                clamp01(0.2126f * current_rgb_nchw[p] +
                        0.7152f * current_rgb_nchw[input_plane + p] +
                        0.0722f * current_rgb_nchw[input_plane * 2u + p]);
        }
    }

    const bool compatible = previous_luma_.size() == luma.size() &&
        previous_output_.size() == current_output_rgb_nchw.size() &&
        previous_input_width_ == input_width && previous_input_height_ == input_height &&
        previous_output_width_ == output_width && previous_output_height_ == output_height;
    TemporalStats stats{};

    if (compatible) {
        constexpr int blocks_x = (kGridWidth + kBlock - 1) / kBlock;
        constexpr int blocks_y = (kGridHeight + kBlock - 1) / kBlock;
        struct Motion { int dx{0}; int dy{0}; float error{1.0f}; bool consistent{false}; };
        std::vector<Motion> motion(static_cast<std::size_t>(blocks_x) * blocks_y);
        double total_error = 0.0;
        double total_dx = 0.0, total_dy = 0.0;
        std::size_t motion_count = 0;

        for (int by = 0; by < blocks_y; ++by) {
            for (int bx = 0; bx < blocks_x; ++bx) {
                const int x0 = bx * kBlock, y0 = by * kBlock;
                const int x1 = std::min(kGridWidth, x0 + kBlock);
                const int y1 = std::min(kGridHeight, y0 + kBlock);
                float best_error = std::numeric_limits<float>::max();
                int best_dx = 0, best_dy = 0;
                for (int dy = -kSearch; dy <= kSearch; ++dy) {
                    for (int dx = -kSearch; dx <= kSearch; ++dx) {
                        float error = 0.0f;
                        int samples = 0;
                        for (int y = y0; y < y1; ++y) {
                            const int py = y + dy;
                            if (py < 0 || py >= kGridHeight) continue;
                            for (int x = x0; x < x1; ++x) {
                                const int px = x + dx;
                                if (px < 0 || px >= kGridWidth) continue;
                                const auto ci = static_cast<std::size_t>(y) * kGridWidth + x;
                                const auto pi = static_cast<std::size_t>(py) * kGridWidth + px;
                                error += std::abs(luma[ci] - previous_luma_[pi]);
                                ++samples;
                            }
                        }
                        if (samples) error /= static_cast<float>(samples);
                        else error = 1.0f;
                        const int candidate_distance = dx * dx + dy * dy;
                        const int best_distance = best_dx * best_dx + best_dy * best_dy;
                        if (error < best_error - 1.0e-6f ||
                            (std::abs(error - best_error) <= 1.0e-6f &&
                             candidate_distance < best_distance)) {
                            best_error = error; best_dx = dx; best_dy = dy;
                        }
                    }
                }
                // Forward/backward consistency rejects occluded or ambiguous blocks.
                float reverse_error = std::numeric_limits<float>::max();
                int reverse_dx = 0, reverse_dy = 0;
                for (int rdy = -best_dy - 1; rdy <= -best_dy + 1; ++rdy) {
                    for (int rdx = -best_dx - 1; rdx <= -best_dx + 1; ++rdx) {
                        float error = 0.0f;
                        int samples = 0;
                        for (int y = y0; y < y1; y += 2) {
                            const int py = y + best_dy;
                            const int cy = py + rdy;
                            if (py < 0 || py >= kGridHeight || cy < 0 || cy >= kGridHeight) continue;
                            for (int x = x0; x < x1; x += 2) {
                                const int px = x + best_dx;
                                const int cx = px + rdx;
                                if (px < 0 || px >= kGridWidth || cx < 0 || cx >= kGridWidth) continue;
                                const auto pi = static_cast<std::size_t>(py) * kGridWidth + px;
                                const auto ci = static_cast<std::size_t>(cy) * kGridWidth + cx;
                                error += std::abs(previous_luma_[pi] - luma[ci]);
                                ++samples;
                            }
                        }
                        if (samples) error /= static_cast<float>(samples);
                        else error = 1.0f;
                        const int candidate_distance = rdx * rdx + rdy * rdy;
                        const int best_distance = reverse_dx * reverse_dx + reverse_dy * reverse_dy;
                        if (error < reverse_error - 1.0e-6f ||
                            (std::abs(error - reverse_error) <= 1.0e-6f &&
                             candidate_distance < best_distance)) {
                            reverse_error = error;
                            reverse_dx = rdx;
                            reverse_dy = rdy;
                        }
                    }
                }
                auto& m = motion[static_cast<std::size_t>(by) * blocks_x + bx];
                m.dx = best_dx; m.dy = best_dy; m.error = best_error;
                m.consistent = std::abs(best_dx + reverse_dx) <= 1 &&
                               std::abs(best_dy + reverse_dy) <= 1 &&
                               reverse_error < 0.16f;
                total_error += best_error;
                total_dx += best_dx;
                total_dy += best_dy;
                ++motion_count;
            }
        }

        stats.mean_motion_error = motion_count ? total_error / motion_count : 1.0;
        if (motion_count) {
            stats.mean_motion_x_pixels = total_dx / motion_count * input_width / kGridWidth;
            stats.mean_motion_y_pixels = total_dy / motion_count * input_height / kGridHeight;
        }
        stats.scene_cut = stats.mean_motion_error > kSceneCutThreshold;
        if (!stats.scene_cut) {
            double confidence_sum = 0.0;
            bool history_applied = false;
            for (int y = 0; y < output_height; ++y) {
                const int gy = std::min(kGridHeight - 1, (y * kGridHeight) / output_height);
                const int by = std::min(blocks_y - 1, gy / kBlock);
                for (int x = 0; x < output_width; ++x) {
                    const int gx = std::min(kGridWidth - 1, (x * kGridWidth) / output_width);
                    const int bx = std::min(blocks_x - 1, gx / kBlock);
                    const auto& m = motion[static_cast<std::size_t>(by) * blocks_x + bx];
                    const float confidence = m.consistent
                        ? std::clamp(1.0f - m.error * 8.0f, 0.0f, 1.0f) : 0.0f;
                    confidence_sum += confidence;
                    if (confidence < 0.15f) continue;
                    const int px = x + static_cast<int>(std::lround(
                        static_cast<double>(m.dx) * output_width / kGridWidth));
                    const int py = y + static_cast<int>(std::lround(
                        static_cast<double>(m.dy) * output_height / kGridHeight));
                    if (px < 0 || py < 0 || px >= output_width || py >= output_height) continue;
                    history_applied = true;
                    const std::size_t dst = static_cast<std::size_t>(y) * output_width + x;
                    const std::size_t src = static_cast<std::size_t>(py) * output_width + px;
                    const float weight = kMaxTemporalWeight * confidence;
                    for (int channel = 0; channel < 3; ++channel) {
                        const std::size_t plane = static_cast<std::size_t>(channel) * output_plane;
                        const float raw_now = current_output_rgb_nchw[plane + dst];
                        const float now_value = std::isfinite(raw_now) ? raw_now : 0.0f;
                        const float raw_old = previous_output_[plane + src];
                        const float old_value = std::isfinite(raw_old) ? raw_old : now_value;
                        current_output_rgb_nchw[plane + dst] = now_value + (old_value - now_value) * weight;
                    }
                }
            }
            stats.mean_confidence = confidence_sum / static_cast<double>(output_plane);
            stats.history_used = history_applied;
        }
    } else {
        stats.scene_cut = !previous_luma_.empty();
    }

    previous_luma_ = std::move(luma);
    previous_output_ = current_output_rgb_nchw;
    previous_input_width_ = input_width;
    previous_input_height_ = input_height;
    previous_output_width_ = output_width;
    previous_output_height_ = output_height;
    return stats;
}

} // namespace aiu1
