#pragma once

#include "aiu1/frame_queue.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>

#include <d3d11.h>
#include <wrl/client.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>

namespace aiu1 {

struct CapturedD3D11Frame final {
    std::uint64_t sequence{0};
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFrame frame{nullptr};
    Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
    winrt::Windows::Graphics::SizeInt32 content_size{};
};

// The owner thread must already be initialized for WinRT/COM. The capture
// surface is held as a D3D11 texture; this class does not read pixels to CPU.
class GraphicsCaptureSource final {
public:
    GraphicsCaptureSource() = default;
    ~GraphicsCaptureSource();

    GraphicsCaptureSource(const GraphicsCaptureSource&) = delete;
    GraphicsCaptureSource& operator=(const GraphicsCaptureSource&) = delete;

    // adapter_index comes from enumerate_gpu_adapters(). Instances are single-use.
    void start(HWND target_window, std::uint32_t adapter_index);
    void stop() noexcept;

    [[nodiscard]] bool is_running() const noexcept;
    [[nodiscard]] long last_error() const noexcept;
    [[nodiscard]] std::uint64_t dropped_frames() const noexcept;
    [[nodiscard]] std::optional<CapturedD3D11Frame> try_get_latest();
    [[nodiscard]] std::optional<CapturedD3D11Frame> wait_get_latest();

private:
    using FramePool = winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool;
    using CaptureItem = winrt::Windows::Graphics::Capture::GraphicsCaptureItem;
    using CaptureSession = winrt::Windows::Graphics::Capture::GraphicsCaptureSession;
    using Direct3DDevice =
        winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;

    void create_device(std::uint32_t adapter_index);
    void on_frame_arrived(
        FramePool const& sender,
        winrt::Windows::Foundation::IInspectable const& args) noexcept;

    Microsoft::WRL::ComPtr<ID3D11Device> d3d_device_;
    Direct3DDevice winrt_device_{nullptr};
    CaptureItem item_{nullptr};
    FramePool frame_pool_{nullptr};
    CaptureSession session_{nullptr};
    FramePool::FrameArrived_revoker frame_arrived_;

    LatestFrameQueue<CapturedD3D11Frame> frames_{2};
    mutable std::mutex callback_mutex_;
    std::atomic<bool> running_{false};
    std::atomic<bool> started_{false};
    std::atomic<long> last_error_{0};
    std::atomic<std::uint64_t> sequence_{0};
    winrt::Windows::Graphics::SizeInt32 last_size_{};
};

} // namespace aiu1
