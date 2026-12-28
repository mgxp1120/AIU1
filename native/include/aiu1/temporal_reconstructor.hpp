#pragma once

#include <cstddef>
#include <vector>

namespace aiu1 {

struct TemporalStats {
    bool history_used{false};
    bool scene_cut{false};
    double mean_motion_error{0.0};
    double mean_motion_x_pixels{0.0};
    double mean_motion_y_pixels{0.0};
    double mean_confidence{0.0};
};

// CPU reference implementation for motion-compensated temporal stabilization.
// Motion is estimated on a small luminance pyramid; only confident, in-bounds
// reprojections are blended into the current neural output.
class TemporalReconstructor final {
public:
    TemporalStats process(const float* current_rgb_nchw,
                          int input_width, int input_height,
                          std::vector<float>& current_output_rgb_nchw,
                          int output_width, int output_height);
    void reset() noexcept;

private:
    std::vector<float> previous_luma_;
    std::vector<float> previous_output_;
    int previous_input_width_{0};
    int previous_input_height_{0};
    int previous_output_width_{0};
    int previous_output_height_{0};
};

} // namespace aiu1
