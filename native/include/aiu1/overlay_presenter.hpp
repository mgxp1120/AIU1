#pragma once

#include <Windows.h>
#include <QImage>

namespace aiu1 {
class OverlayPresenter final {
public:
    OverlayPresenter();
    ~OverlayPresenter();
    OverlayPresenter(const OverlayPresenter&) = delete;
    OverlayPresenter& operator=(const OverlayPresenter&) = delete;
    void present(HWND target, const QImage& frame);
    void hide() noexcept;
private:
    void ensure_window();
    void ensure_bitmap(int width, int height);
    HWND window_{nullptr};
    HDC memory_dc_{nullptr};
    HBITMAP bitmap_{nullptr};
    HGDIOBJ previous_bitmap_{nullptr};
    void* pixels_{nullptr};
    int width_{0};
    int height_{0};
};
} // namespace aiu1
