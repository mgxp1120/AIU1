#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <Windows.h>

namespace aiu1 {

struct TargetWindowInfo final {
    HWND handle{nullptr};
    std::uint32_t process_id{0};
    std::wstring title;
    std::wstring class_name;
    std::uint32_t client_width{0};
    std::uint32_t client_height{0};
};

// Returns visible, non-minimized top-level windows with a useful client area.
// This only discovers candidate windows; it does not capture or modify them.
[[nodiscard]] std::vector<TargetWindowInfo> enumerate_target_windows(
    std::uint32_t minimum_width = 320,
    std::uint32_t minimum_height = 200);

} // namespace aiu1
