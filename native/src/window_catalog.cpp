#include "aiu1/window_catalog.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace aiu1 {
namespace {

struct EnumerationContext final {
    std::vector<TargetWindowInfo>* output;
    std::uint32_t minimum_width;
    std::uint32_t minimum_height;
};

BOOL CALLBACK enumerate_window(HWND window, LPARAM parameter) {
    auto* context = reinterpret_cast<EnumerationContext*>(parameter);
    if (context == nullptr || context->output == nullptr) {
        return FALSE;
    }
    if (!IsWindowVisible(window) || IsIconic(window)) {
        return TRUE;
    }
    if (GetWindow(window, GW_OWNER) != nullptr) {
        return TRUE;
    }

    const LONG_PTR extended_style = GetWindowLongPtrW(window, GWL_EXSTYLE);
    if ((extended_style & WS_EX_TOOLWINDOW) != 0) {
        return TRUE;
    }

    const int title_length = GetWindowTextLengthW(window);
    if (title_length <= 0) {
        return TRUE;
    }

    RECT client{};
    if (!GetClientRect(window, &client)) {
        return TRUE;
    }
    const auto width = static_cast<std::uint32_t>(
        std::max<LONG>(0, client.right - client.left));
    const auto height = static_cast<std::uint32_t>(
        std::max<LONG>(0, client.bottom - client.top));
    if (width < context->minimum_width || height < context->minimum_height) {
        return TRUE;
    }

    TargetWindowInfo item{};
    item.handle = window;
    item.client_width = width;
    item.client_height = height;
    item.title.resize(static_cast<std::size_t>(title_length) + 1);
    const int copied_title = GetWindowTextW(
        window, item.title.data(), static_cast<int>(item.title.size()));
    if (copied_title <= 0) {
        return TRUE;
    }
    item.title.resize(static_cast<std::size_t>(copied_title));

    item.class_name.resize(256);
    const int copied_class = GetClassNameW(
        window, item.class_name.data(), static_cast<int>(item.class_name.size()));
    if (copied_class > 0) {
        item.class_name.resize(static_cast<std::size_t>(copied_class));
    } else {
        item.class_name.clear();
    }

    DWORD process_id = 0;
    (void)GetWindowThreadProcessId(window, &process_id);
    item.process_id = process_id;
    context->output->push_back(std::move(item));
    return TRUE;
}

} // namespace

std::vector<TargetWindowInfo> enumerate_target_windows(
    std::uint32_t minimum_width,
    std::uint32_t minimum_height) {
    std::vector<TargetWindowInfo> result;
    EnumerationContext context{&result, minimum_width, minimum_height};
    (void)EnumWindows(enumerate_window, reinterpret_cast<LPARAM>(&context));
    return result;
}

} // namespace aiu1
