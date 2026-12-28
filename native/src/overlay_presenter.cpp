#include "aiu1/overlay_presenter.hpp"
#include <cstdint>
#include <cstring>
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
void OverlayPresenter::present(HWND target, const QImage& frame) {
    if (!target || !IsWindow(target) || frame.isNull())
        throw std::invalid_argument("Janela alvo e frame válido são obrigatórios para o overlay.");
    if (IsIconic(target)) { hide(); return; }
    RECT client{};
    if (!GetClientRect(target, &client)) throw std::runtime_error("GetClientRect falhou.");
    POINT origin{client.left, client.top};
    if (!ClientToScreen(target, &origin)) throw std::runtime_error("ClientToScreen falhou.");
    const int width = client.right - client.left;
    const int height = client.bottom - client.top;
    if (width <= 0 || height <= 0 || width > 8192 || height > 8192) { hide(); return; }
    ensure_window();
    QImage output = frame.convertToFormat(QImage::Format_ARGB32_Premultiplied);
    if (output.width() != width || output.height() != height)
        output = output.scaled(width, height, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    ensure_bitmap(width, height);
    const std::size_t bytes = static_cast<std::size_t>(width) * 4u;
    for (int y = 0; y < height; ++y)
        std::memcpy(static_cast<std::uint8_t*>(pixels_) + static_cast<std::size_t>(y) * bytes,
                    output.constScanLine(y), bytes);
    POINT destination{origin.x, origin.y};
    SIZE size{width, height};
    POINT source{0, 0};
    BLENDFUNCTION blend{AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
    if (!UpdateLayeredWindow(window_, nullptr, &destination, &size, memory_dc_,
        &source, 0, &blend, ULW_ALPHA))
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
