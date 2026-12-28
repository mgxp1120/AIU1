#include "aiu1/gpu_device.hpp"

#include <array>
#include <limits>

#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

namespace aiu1 {
namespace {

using Microsoft::WRL::ComPtr;

GpuVendor detect_vendor(std::uint32_t vendor_id) noexcept {
    switch (vendor_id) {
    case 0x10DE:
        return GpuVendor::Nvidia;
    case 0x1002:
    case 0x1022:
        return GpuVendor::Amd;
    case 0x8086:
        return GpuVendor::Intel;
    default:
        return GpuVendor::Unknown;
    }
}

bool create_d3d11_device(
    IDXGIAdapter1* adapter,
    D3D_FEATURE_LEVEL& selected_level,
    HRESULT& status) noexcept {

    constexpr std::array<D3D_FEATURE_LEVEL, 2> levels{
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
    };

    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    status = D3D11CreateDevice(
        adapter,
        D3D_DRIVER_TYPE_UNKNOWN,
        nullptr,
        0,
        levels.data(),
        static_cast<UINT>(levels.size()),
        D3D11_SDK_VERSION,
        device.GetAddressOf(),
        &selected_level,
        context.GetAddressOf());

    // Windows 7-era runtimes may reject the 11.1 enum with E_INVALIDARG.
    // Retry at 11.0 rather than marking an otherwise capable adapter failed.
    if (status == E_INVALIDARG) {
        constexpr D3D_FEATURE_LEVEL fallback = D3D_FEATURE_LEVEL_11_0;
        status = D3D11CreateDevice(
            adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            nullptr,
            0,
            &fallback,
            1,
            D3D11_SDK_VERSION,
            device.ReleaseAndGetAddressOf(),
            &selected_level,
            context.ReleaseAndGetAddressOf());
    }
    return SUCCEEDED(status);
}

} // namespace

const wchar_t* vendor_name(GpuVendor vendor) noexcept {
    switch (vendor) {
    case GpuVendor::Nvidia:
        return L"NVIDIA";
    case GpuVendor::Amd:
        return L"AMD";
    case GpuVendor::Intel:
        return L"Intel";
    default:
        return L"Desconhecido";
    }
}

std::vector<GpuAdapterInfo> enumerate_gpu_adapters() {
    std::vector<GpuAdapterInfo> result;
    ComPtr<IDXGIFactory1> factory;
    HRESULT status = CreateDXGIFactory1(
        __uuidof(IDXGIFactory1),
        reinterpret_cast<void**>(factory.GetAddressOf()));
    if (FAILED(status)) {
        return result;
    }

    for (UINT index = 0;; ++index) {
        ComPtr<IDXGIAdapter1> adapter;
        status = factory->EnumAdapters1(index, adapter.GetAddressOf());
        if (status == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        if (FAILED(status)) {
            continue;
        }

        DXGI_ADAPTER_DESC1 desc{};
        status = adapter->GetDesc1(&desc);
        if (FAILED(status)) {
            continue;
        }

        GpuAdapterInfo info{};
        info.name = desc.Description;
        info.vendor_id = desc.VendorId;
        info.device_id = desc.DeviceId;
        info.vendor = detect_vendor(desc.VendorId);
        info.dedicated_video_memory_bytes =
            static_cast<std::uint64_t>(desc.DedicatedVideoMemory);
        info.software_adapter = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;

        if (!info.software_adapter) {
            D3D_FEATURE_LEVEL feature_level{};
            HRESULT device_status = S_OK;
            info.d3d11_device_created = create_d3d11_device(
                adapter.Get(), feature_level, device_status);
            info.d3d11_status = static_cast<long>(device_status);
            if (info.d3d11_device_created) {
                info.d3d_feature_level = static_cast<std::uint32_t>(feature_level);
            }
        }
        result.push_back(std::move(info));
    }
    return result;
}

} // namespace aiu1
