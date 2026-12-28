#include "aiu1/config.hpp"
#include "aiu1/gpu_device.hpp"
#include "aiu1/onnx_runtime.hpp"
#include "aiu1/window_catalog.hpp"
#include <iomanip>
#include <iostream>
namespace {
void print_bytes(std::uint64_t bytes) {
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    std::wcout << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / gib) << L" GiB";
}
}
int wmain() {
    std::wcout << L"AIU1 native diagnostics 0.1.0\n\n";
    std::wcout << L"Perfis de resolução (fixos):\n";
    for (const auto& profile : aiu1::kResolutionProfiles)
        std::wcout << L"  " << profile.name << L": " << profile.input_width << L"x" << profile.input_height
            << L" -> " << profile.output_width << L"x" << profile.output_height << L"\n";
    std::wcout << L"\nNíveis de potência neural (fixos):\n";
    for (const auto& profile : aiu1::kPowerProfiles)
        std::wcout << L"  " << profile.name << L": blocos=" << static_cast<unsigned>(profile.active_blocks)
            << L", refinamento=" << (profile.use_max_refinement ? L"sim" : L"não") << L"\n";
    std::wcout << L"\nRuntime ONNX: "
        << (aiu1::OnnxRuntimeEngine::is_compiled() ? L"compilado" : L"não configurado") << L"\n";
    if (aiu1::OnnxRuntimeEngine::is_compiled()) {
        const auto providers = aiu1::OnnxRuntimeEngine::available_providers();
        std::wcout << L"Execution Providers:";
        for (const auto& provider : providers)
            std::wcout << L" " << std::wstring(provider.begin(), provider.end());
        std::wcout << L"\n";
    }
    const auto adapters = aiu1::enumerate_gpu_adapters();
    std::wcout << L"\nAdaptadores DXGI encontrados: " << adapters.size() << L"\n";
    for (const auto& adapter : adapters) {
        std::wcout << L"\n  [" << adapter.adapter_index << L"] " << adapter.name << L"\n"
            << L"    Fabricante: " << aiu1::vendor_name(adapter.vendor) << L" (0x"
            << std::hex << adapter.vendor_id << L")\n" << std::dec << L"    VRAM dedicada: ";
        print_bytes(adapter.dedicated_video_memory_bytes);
        std::wcout << L"\n    Tipo: " << (adapter.software_adapter ? L"software/virtual" : L"hardware")
            << L"\n    Dispositivo D3D11: " << (adapter.d3d11_device_created ? L"criado" : L"indisponível") << L"\n";
        if (adapter.d3d11_device_created)
            std::wcout << L"    Feature level: 0x" << std::hex << adapter.d3d_feature_level << std::dec << L"\n";
        else if (!adapter.software_adapter)
            std::wcout << L"    HRESULT: 0x" << std::hex
                << static_cast<unsigned long>(adapter.d3d11_status) << std::dec << L"\n";
    }
    const auto windows = aiu1::enumerate_target_windows();
    std::wcout << L"\nJanelas candidatas para captura: " << windows.size() << L"\n";
    for (const auto& window : windows)
        std::wcout << L"  " << window.title << L" [" << window.client_width << L"x"
            << window.client_height << L", PID " << window.process_id << L"]\n";
    if (adapters.empty())
        std::wcout << L"\nNenhum adaptador DXGI enumerável. Fallback explícito para CPU será necessário.\n";
    std::wcout << L"\nDiagnóstico concluído. Captura, inferência e apresentação em tempo real ainda não estão conectadas.\n";
    return 0;
}
