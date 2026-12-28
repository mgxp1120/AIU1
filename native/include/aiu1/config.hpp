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
};

struct ResolutionProfile final {
    ResolutionMode mode;
    std::string_view name;
    std::uint32_t input_width;
    std::uint32_t input_height;
    std::uint32_t output_width;
    std::uint32_t output_height;
};

inline constexpr std::array<ResolutionProfile, 3> kResolutionProfiles{{
    {ResolutionMode::Quality, "Qualidade", 1280, 720, 1920, 1080},
    {ResolutionMode::Balanced, "Equilibrado", 960, 540, 1920, 1080},
    {ResolutionMode::Performance, "Desempenho", 854, 480, 1920, 1080},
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
    std::string_view name;
    std::uint8_t active_blocks;
    bool use_max_refinement;
};

inline constexpr std::array<PowerProfile, 5> kPowerProfiles{{
    {AiPower::Disabled, "Desativada", 0, false},
    {AiPower::Light, "Leve", 2, false},
    {AiPower::Balanced, "Equilibrada", 4, false},
    {AiPower::High, "Alta", 6, false},
    {AiPower::Maximum, "Máxima", 6, true},
}};

static_assert(kResolutionProfiles.size() == 3);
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
