#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <Windows.h>

namespace aiu1 {

enum class GpuVendor : std::uint8_t {
    Unknown,
    Software,
    Nvidia,
    Amd,
    Intel,
};

struct GpuAdapterInfo final {
    std::uint32_t adapter_index{0};
    std::wstring name;
    GpuVendor vendor{GpuVendor::Unknown};
    std::uint32_t vendor_id{0};
    std::uint32_t device_id{0};
    std::uint64_t dedicated_video_memory_bytes{0};
    bool software_adapter{false};
    bool d3d11_device_created{false};
    std::uint32_t d3d_feature_level{0};
    long d3d11_status{0};
};

[[nodiscard]] const wchar_t* vendor_name(GpuVendor vendor) noexcept;
[[nodiscard]] std::vector<GpuAdapterInfo> enumerate_gpu_adapters();

} // namespace aiu1
