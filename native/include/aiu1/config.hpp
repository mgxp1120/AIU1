#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace aiu1 {

enum class ResolutionMode : std::uint8_t {
    Quality = 0,
    Balanced = 1,
    Performance = 2,
    UltraPerformance = 3,
};

struct ResolutionProfile final {
    ResolutionMode mode;
    std::wstring_view name;
    std::uint32_t input_width;
    std::uint32_t input_height;
    std::uint32_t output_width;
    std::uint32_t output_height;
};

inline constexpr std::array<ResolutionProfile, 4> kResolutionProfiles{{
    {ResolutionMode::Quality, L"Qualidade", 1280, 720, 1920, 1080},
    {ResolutionMode::Balanced, L"Equilibrado", 960, 540, 1920, 1080},
    {ResolutionMode::Performance, L"Desempenho", 854, 480, 1920, 1080},
    {ResolutionMode::UltraPerformance, L"Ultra-desempenho", 640, 360, 1920, 1080},
}};

enum class AiPower : std::uint8_t {
    Disabled = 0,
    Light = 1,
    Balanced = 2,
    High = 3,
    Maximum = 4,
};

struct PowerProfile final {
    AiPower power;
    std::wstring_view name;
    std::uint8_t active_blocks;
    bool use_max_refinement;
};

inline constexpr std::array<PowerProfile, 5> kPowerProfiles{{
    {AiPower::Disabled, L"Desativada", 0, false},
    {AiPower::Light, L"Leve", 2, false},
    {AiPower::Balanced, L"Equilibrada", 4, false},
    {AiPower::High, L"Alta", 6, false},
    {AiPower::Maximum, L"Máxima", 6, true},
}};

static_assert(kResolutionProfiles.size() == 4);
static_assert(kPowerProfiles.size() == 5);

[[nodiscard]] constexpr const ResolutionProfile& resolution_profile(
    ResolutionMode mode) noexcept {
    return kResolutionProfiles[static_cast<std::size_t>(mode)];
}

[[nodiscard]] constexpr const PowerProfile& power_profile(
    AiPower power) noexcept {
    return kPowerProfiles[static_cast<std::size_t>(power)];
}

} // namespace aiu1
