#include "aiu1/graphics_capture_source.hpp"

#include <array>
#include <stdexcept>
#include <utility>

#include <dxgi1_2.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <wrl/client.h>

namespace aiu1 {
namespace {

using Microsoft::WRL::ComPtr;
using winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool;
using winrt::Windows::Graphics::Capture::GraphicsCaptureItem;
using winrt::Windows::Graphics::DirectX::DirectXPixelFormat;
using winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;

constexpr int kCaptureBufferCount = 3;

GraphicsCaptureItem create_capture_item(HWND window) {
    auto activation_factory = winrt::get_activation_factory<GraphicsCaptureItem>();
    auto interop_factory = activation_factory.as<IGraphicsCaptureItemInterop>();
    GraphicsCaptureItem item{nullptr};
    winrt::check_hresult(interop_factory->CreateForWindow(
        window,
        winrt::guid_of<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem>(),
        reinterpret_cast<void**>(winrt::put_abi(item))));
    return item;
}

IDirect3DDevice wrap_d3d11_device(ID3D11Device* device) {
    ComPtr<IDXGIDevice> dxgi_device;
    winrt::check_hresult(device->QueryInterface(IID_PPV_ARGS(&dxgi_device)));
    winrt::com_ptr<IInspectable> inspectable;
    winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(
        dxgi_device.Get(), inspectable.put()));
    return inspectable.as<IDirect3DDevice>();
}

} // namespace

GraphicsCaptureSource::~GraphicsCaptureSource() {
    stop();
}

void GraphicsCaptureSource::create_device(std::uint32_t adapter_index) {
    ComPtr<IDXGIFactory1> factory;
    winrt::check_hresult(CreateDXGIFactory1(
        __uuidof(IDXGIFactory1),
        reinterpret_cast<void**>(factory.GetAddressOf())));

    ComPtr<IDXGIAdapter1> adapter;
    winrt::check_hresult(factory->EnumAdapters1(adapter_index, adapter.GetAddressOf()));

    DXGI_ADAPTER_DESC1 description{};
    winrt::check_hresult(adapter->GetDesc1(&description));
    if ((description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) {
        throw std::runtime_error("A software DXGI adapter cannot be used for game capture.");
    }

    constexpr std::array<D3D_FEATURE_LEVEL, 2> levels{
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
    };
    D3D_FEATURE_LEVEL selected_level{};
    ComPtr<ID3D11DeviceContext> context;
    HRESULT status = D3D11CreateDevice(
        adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        levels.data(), static_cast<UINT>(levels.size()),
        D3D11_SDK_VERSION, d3d_device_.GetAddressOf(),
        &selected_level, context.GetAddressOf());

    if (status == E_INVALIDARG) {
        constexpr D3D_FEATURE_LEVEL fallback = D3D_FEATURE_LEVEL_11_0;
        status = D3D11CreateDevice(
            adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            &fallback, 1, D3D11_SDK_VERSION,
            d3d_device_.ReleaseAndGetAddressOf(),
            &selected_level, context.ReleaseAndGetAddressOf());
    }
    winrt::check_hresult(status);
    winrt_device_ = wrap_d3d11_device(d3d_device_.Get());
}

void GraphicsCaptureSource::start(HWND target_window, std::uint32_t adapter_index) {
    bool expected = false;
    if (!started_.compare_exchange_strong(expected, true)) {
        throw std::logic_error("GraphicsCaptureSource instances can only be started once.");
    }
    if (target_window == nullptr || !IsWindow(target_window)) {
        throw std::invalid_argument("The requested target HWND is not a valid window.");
    }
    if (!CaptureSession::IsSupported()) {
        throw winrt::hresult_not_implemented();
    }

    create_device(adapter_index);

    auto activation_factory = winrt::get_activation_factory<CaptureItem>();
    auto interop_factory = activation_factory.as<IGraphicsCaptureItemInterop>();
    interop_factory->CreateForWindow(
        target_window,
        winrt::guid_of<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem>(),
        reinterpret_cast<void**>(winrt::put_abi(item_)));

    last_size_ = item_.Size();
    if (last_size_.Width <= 0 || last_size_.Height <= 0) {
        throw std::runtime_error("The target window has an empty capture size.");
    }

    frame_pool_ = FramePool::CreateFreeThreaded(
        winrt_device_,
        DirectXPixelFormat::B8G8R8A8UIntNormalized,
        kCaptureBufferCount,
        last_size_);
    session_ = frame_pool_.CreateCaptureSession(item_);
    frame_arrived_ = frame_pool_.FrameArrived(
        winrt::auto_revoke,
        { this, &GraphicsCaptureSource::on_frame_arrived });

    last_error_.store(0);
    running_.store(true);
    session_.StartCapture();
}

void GraphicsCaptureSource::stop() noexcept {
    running_.store(false);
    frames_.close();
    try {
        std::lock_guard lock(callback_mutex_);
        frame_arrived_.revoke();
        if (session_) {
            session_.Close();
            session_ = nullptr;
        }
        if (frame_pool_) {
            frame_pool_.Close();
            frame_pool_ = nullptr;
        }
        item_ = nullptr;
        winrt_device_ = nullptr;
        d3d_device_.Reset();
    } catch (...) {
    }
}

bool GraphicsCaptureSource::is_running() const noexcept {
    return running_.load();
}

long GraphicsCaptureSource::last_error() const noexcept {
    return last_error_.load();
}

std::uint64_t GraphicsCaptureSource::dropped_frames() const noexcept {
    return frames_.dropped_frames();
}

std::optional<CapturedD3D11Frame> GraphicsCaptureSource::try_get_latest() {
    return frames_.try_pop_latest();
}

std::optional<CapturedD3D11Frame> GraphicsCaptureSource::wait_get_latest() {
    return frames_.wait_pop_latest();
}

void GraphicsCaptureSource::on_frame_arrived(
    FramePool const& sender,
    winrt::Windows::Foundation::IInspectable const&) noexcept {
    try {
        std::lock_guard lock(callback_mutex_);
        if (!running_.load()) return;

        auto frame = sender.TryGetNextFrame();
        if (!frame) return;

        const auto content_size = frame.ContentSize();
        if (content_size.Width <= 0 || content_size.Height <= 0) return;

        if (content_size.Width != last_size_.Width ||
            content_size.Height != last_size_.Height) {
            frame = nullptr;
            last_size_ = content_size;
            frame_pool_.Recreate(
                winrt_device_,
                DirectXPixelFormat::B8G8R8A8UIntNormalized,
                kCaptureBufferCount,
                last_size_);
            return;
        }

        auto surface = frame.Surface();
        auto dxgi_access = surface.as<IDirect3DDxgiInterfaceAccess>();
        ComPtr<ID3D11Texture2D> texture;
        winrt::check_hresult(dxgi_access->GetInterface(IID_PPV_ARGS(&texture)));

        CapturedD3D11Frame captured{};
        captured.sequence = sequence_.fetch_add(1) + 1;
        captured.content_size = content_size;
        captured.texture = std::move(texture);
        captured.frame = std::move(frame);
        (void)frames_.push(std::move(captured));
    } catch (const winrt::hresult_error& error) {
        last_error_.store(static_cast<long>(error.code()));
        running_.store(false);
        frames_.close();
    } catch (...) {
        last_error_.store(static_cast<long>(E_FAIL));
        running_.store(false);
        frames_.close();
    }
}

} // namespace aiu1
