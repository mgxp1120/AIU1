#include "aiu1/overlay_presenter.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace aiu1 {
namespace {
constexpr wchar_t kOverlayClass[] = L"AIU1_ClickThroughOverlay";
LRESULT CALLBACK overlay_window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    switch (message) {
    case WM_NCHITTEST: return HTTRANSPARENT;
    case WM_MOUSEACTIVATE: return MA_NOACTIVATE;
    case WM_ERASEBKGND: return 1;
    default: return DefWindowProcW(window, message, wparam, lparam);
    }
}
void pump_overlay_messages() {
    MSG message{};
    while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
}
}
OverlayPresenter::OverlayPresenter() = default;
OverlayPresenter::~OverlayPresenter() {
    hide();
    if (window_) DestroyWindow(window_);
    if (previous_bitmap_ && memory_dc_) SelectObject(memory_dc_, previous_bitmap_);
    if (bitmap_) DeleteObject(bitmap_);
    if (memory_dc_) DeleteDC(memory_dc_);
}
void OverlayPresenter::ensure_window() {
    if (window_) return;
    const HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.hInstance = instance;
    wc.lpfnWndProc = overlay_window_proc;
    wc.lpszClassName = kOverlayClass;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    if (!RegisterClassExW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
        throw std::runtime_error("Não foi possível registrar a classe da janela overlay.");
    window_ = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW |
        WS_EX_NOACTIVATE | WS_EX_LAYERED, kOverlayClass, L"AIU1 Output", WS_POPUP,
        0, 0, 1, 1, nullptr, nullptr, instance, nullptr);
    if (!window_) throw std::runtime_error("Não foi possível criar a janela overlay.");
}
void OverlayPresenter::ensure_bitmap(int width, int height) {
    if (width == width_ && height == height_ && bitmap_) return;
    if (previous_bitmap_ && memory_dc_) SelectObject(memory_dc_, previous_bitmap_);
    if (bitmap_) DeleteObject(bitmap_);
    if (memory_dc_) DeleteDC(memory_dc_);
    memory_dc_ = CreateCompatibleDC(nullptr);
    if (!memory_dc_) throw std::runtime_error("CreateCompatibleDC falhou para o overlay.");
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = width;
    info.bmiHeader.biHeight = -height;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    bitmap_ = CreateDIBSection(memory_dc_, &info, DIB_RGB_COLORS, &pixels_, nullptr, 0);
    if (!bitmap_ || !pixels_) throw std::runtime_error("CreateDIBSection falhou para o overlay.");
    previous_bitmap_ = SelectObject(memory_dc_, bitmap_);
    width_ = width;
    height_ = height;
}
void OverlayPresenter::present(HWND target, const float* rgb_planar,
    int frame_width, int frame_height) {
    if (!target || !IsWindow(target) || !rgb_planar ||
        frame_width <= 0 || frame_height <= 0 ||
        frame_width > 8192 || frame_height > 8192)
        throw std::invalid_argument("Janela alvo e tensor RGB válido são obrigatórios para o overlay.");
    if (IsIconic(target)) { hide(); return; }
    RECT client{};
    if (!GetClientRect(target, &client)) throw std::runtime_error("GetClientRect falhou.");
    POINT origin{client.left, client.top};
    if (!ClientToScreen(target, &origin)) throw std::runtime_error("ClientToScreen falhou.");
    const int width = client.right - client.left;
    const int height = client.bottom - client.top;
    if (width <= 0 || height <= 0 || width > 8192 || height > 8192) { hide(); return; }
    ensure_window();
    ensure_bitmap(width, height);

    // Write the NCHW FP32 model output straight into the layered-window DIB.
    // This removes the per-frame 8 MiB QImage allocation and second full-frame
    // copy. The normal 1920x1080 path is a direct pixel walk; scaling is nearest
    // neighbor only when the game client area differs from the model output.
    auto* destination = static_cast<std::uint8_t*>(pixels_);
    const std::size_t plane = static_cast<std::size_t>(frame_width) *
                              static_cast<std::size_t>(frame_height);
    const auto to_byte = [](float value) -> std::uint8_t {
        if (!std::isfinite(value)) return 0u;
        if (value <= 0.0f) return 0u;
        if (value >= 1.0f) return 255u;
        return static_cast<std::uint8_t>(value * 255.0f + 0.5f);
    };
    if (frame_width == width && frame_height == height) {
        // Common 1080p case: no resampling and no per-pixel integer division.
        for (int y = 0; y < height; ++y) {
            const std::size_t row_base = static_cast<std::size_t>(y) *
                                         static_cast<std::size_t>(width);
            for (int x = 0; x < width; ++x) {
                const std::size_t pixel = row_base + static_cast<std::size_t>(x);
                const std::size_t offset = pixel * 4u;
                destination[offset + 0u] = to_byte(rgb_planar[plane * 2u + pixel]);
                destination[offset + 1u] = to_byte(rgb_planar[plane + pixel]);
                destination[offset + 2u] = to_byte(rgb_planar[pixel]);
                destination[offset + 3u] = 255u;
            }
        }
    } else {
        for (int y = 0; y < height; ++y) {
            const int source_y = std::min(frame_height - 1,
                static_cast<int>((static_cast<std::int64_t>(y) * frame_height) / height));
            for (int x = 0; x < width; ++x) {
                const int source_x = std::min(frame_width - 1,
                    static_cast<int>((static_cast<std::int64_t>(x) * frame_width) / width));
                const std::size_t pixel = static_cast<std::size_t>(source_y) *
                    static_cast<std::size_t>(frame_width) + static_cast<std::size_t>(source_x);
                const std::size_t offset = (static_cast<std::size_t>(y) *
                    static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 4u;
                destination[offset + 0u] = to_byte(rgb_planar[plane * 2u + pixel]);
                destination[offset + 1u] = to_byte(rgb_planar[plane + pixel]);
                destination[offset + 2u] = to_byte(rgb_planar[pixel]);
                destination[offset + 3u] = 255u;
            }
        }
    }

    POINT destination_point{origin.x, origin.y};
    SIZE size{width, height};
    POINT source_point{0, 0};
    BLENDFUNCTION blend{AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
    if (!UpdateLayeredWindow(window_, nullptr, &destination_point, &size, memory_dc_,
        &source_point, 0, &blend, ULW_ALPHA))
        throw std::runtime_error("UpdateLayeredWindow falhou ao apresentar o frame.");
    SetWindowPos(window_, HWND_TOPMOST, origin.x, origin.y, width, height,
        SWP_NOACTIVATE | SWP_SHOWWINDOW);
    ShowWindow(window_, SW_SHOWNOACTIVATE);
    pump_overlay_messages();
}
void OverlayPresenter::hide() noexcept {
    if (window_) ShowWindow(window_, SW_HIDE);
}
} // namespace aiu1
