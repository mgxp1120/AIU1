#include "aiu1/config.hpp"
#include "aiu1/gpu_device.hpp"
#include "aiu1/onnx_runtime.hpp"
#include "aiu1/tensor_contract.hpp"
#include "aiu1/window_catalog.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

void print_bytes(std::uint64_t bytes) {
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    std::wcout << std::fixed << std::setprecision(2)
               << (static_cast<double>(bytes) / gib) << L" GiB";
}

void print_shape(const std::wstring& label, const std::vector<std::int64_t>& shape) {
    std::wcout << label << L" [";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) std::wcout << L", ";
        std::wcout << shape[i];
    }
    std::wcout << L"]\n";
}

int validate_model(const std::wstring& model_path, std::optional<int> adapter) {
    try {
        aiu1::OnnxRuntimeEngine engine;
        engine.load(model_path, adapter);
        const auto metadata = engine.model_info();
        if (!metadata.has_value()) {
            throw std::runtime_error("ONNX Runtime loaded no model metadata.");
        }

        auto input_shape = metadata->input_shape;
        if (input_shape[0] == -1) input_shape[0] = 1;
        if (input_shape[1] == -1) input_shape[1] = 3;
        if (input_shape[2] == -1) input_shape[2] = 720;
        if (input_shape[3] == -1) input_shape[3] = 1280;

        const auto input_count = aiu1::checked_rgb_nchw_element_count(input_shape);
        constexpr std::size_t kMaxDiagnosticInputElements = 32u * 1024u * 1024u;
        if (input_count > kMaxDiagnosticInputElements) {
            throw std::runtime_error("Diagnostic input is too large for a safe synthetic test.");
        }

        std::vector<float> synthetic_input(input_count, 0.5f);
        const auto start = std::chrono::steady_clock::now();
        const auto output = engine.run(synthetic_input.data(), synthetic_input.size(), input_shape);
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();

        std::wcout << L"Modelo ONNX validado: " << model_path << L"\n";
        std::wcout << L"Backend ativo: "
                   << std::wstring(engine.active_backend().begin(), engine.active_backend().end()) << L"\n";
        if (!engine.last_error().empty()) {
            std::cerr << "Aviso do backend: " << engine.last_error() << "\n";
        }
        std::wcout << L"Input: " << std::wstring(metadata->input_name.begin(), metadata->input_name.end()) << L"\n";
        std::wcout << L"Output: " << std::wstring(metadata->output_name.begin(), metadata->output_name.end()) << L"\n";
        print_shape(L"Forma de entrada usada: ", input_shape);
        print_shape(L"Forma de saída: ", output.shape);
        std::wcout << L"Inferência de teste: " << std::fixed << std::setprecision(2)
                   << elapsed << L" ms\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Falha na validação ONNX: " << error.what() << "\n";
        return 2;
    }
}

} // namespace

int wmain(int argc, wchar_t* argv[]) {
    if (argc > 1) {
        if (std::wstring(argv[1]) != L"--validate-model" || argc < 3 || argc > 5) {
            std::wcerr << L"Uso: aiu1_diagnostics.exe [--validate-model <arquivo.onnx> "
                          L"[--directml-adapter <indice>]]\n";
            return 2;
        }
        std::optional<int> adapter;
        if (argc == 5) {
            if (std::wstring(argv[3]) != L"--directml-adapter") {
                std::wcerr << L"Argumento esperado: --directml-adapter <indice>\n";
                return 2;
            }
            try {
                adapter = std::stoi(argv[4]);
                if (*adapter < 0) throw std::invalid_argument("negative adapter index");
            } catch (...) {
                std::wcerr << L"Índice do adaptador inválido.\n";
                return 2;
            }
        } else if (argc == 4) {
            std::wcerr << L"Uso: --directml-adapter exige um índice.\n";
            return 2;
        }
        return validate_model(argv[2], adapter);
    }

    std::wcout << L"AIU1 native diagnostics 0.1.0\n\n";
    std::wcout << L"Perfis de resolução (fixos):\n";
    for (const auto& profile : aiu1::kResolutionProfiles) {
        std::wcout << L"  " << profile.name << L": " << profile.input_width << L"x"
                   << profile.input_height << L" -> " << profile.output_width << L"x"
                   << profile.output_height << L"\n";
    }

    std::wcout << L"\nNíveis de potência neural (fixos):\n";
    for (const auto& profile : aiu1::kPowerProfiles) {
        std::wcout << L"  " << profile.name << L": blocos="
                   << static_cast<unsigned>(profile.active_blocks)
                   << L", refinamento=" << (profile.use_max_refinement ? L"sim" : L"não") << L"\n";
    }

    std::wcout << L"\nRuntime ONNX: "
               << (aiu1::OnnxRuntimeEngine::is_compiled() ? L"compilado" : L"não configurado") << L"\n";
    if (aiu1::OnnxRuntimeEngine::is_compiled()) {
        const auto providers = aiu1::OnnxRuntimeEngine::available_providers();
        std::wcout << L"Execution Providers:";
        for (const auto& provider : providers) {
            std::wcout << L" " << std::wstring(provider.begin(), provider.end());
        }
        std::wcout << L"\n";
    }

    const auto adapters = aiu1::enumerate_gpu_adapters();
    std::wcout << L"\nAdaptadores DXGI encontrados: " << adapters.size() << L"\n";
    for (const auto& adapter : adapters) {
        std::wcout << L"\n  [" << adapter.adapter_index << L"] " << adapter.name << L"\n"
                   << L"    Fabricante: " << aiu1::vendor_name(adapter.vendor)
                   << L" (0x" << std::hex << adapter.vendor_id << L")\n"
                   << std::dec << L"    VRAM dedicada: ";
        print_bytes(adapter.dedicated_video_memory_bytes);
        std::wcout << L"\n    Tipo: "
                   << (adapter.software_adapter ? L"software/virtual" : L"hardware")
                   << L"\n    Dispositivo D3D11: "
                   << (adapter.d3d11_device_created ? L"criado" : L"indisponível") << L"\n";
        if (adapter.d3d11_device_created) {
            std::wcout << L"    Feature level: 0x" << std::hex
                       << adapter.d3d_feature_level << std::dec << L"\n";
        } else if (!adapter.software_adapter) {
            std::wcout << L"    HRESULT: 0x" << std::hex
                       << static_cast<unsigned long>(adapter.d3d11_status) << std::dec << L"\n";
        }
    }

    const auto windows = aiu1::enumerate_target_windows();
    std::wcout << L"\nJanelas candidatas para captura: " << windows.size() << L"\n";
    for (const auto& window : windows) {
        std::wcout << L"  " << window.title << L" [" << window.client_width << L"x"
                   << window.client_height << L", PID " << window.process_id << L"]\n";
    }
    if (adapters.empty()) {
        std::wcout << L"\nNenhum adaptador DXGI enumerável. Fallback explícito para CPU será necessário.\n";
    }
    std::wcout << L"\nDiagnóstico concluído. Captura, inferência contínua e apresentação em tempo real ainda não estão conectadas.\n";
    return 0;
}
