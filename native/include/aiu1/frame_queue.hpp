#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace aiu1 {

// A bounded latest-frame queue. If the consumer falls behind, the oldest
// pending item is discarded so stale frames cannot build up unbounded latency.
// This class owns no graphics resources; callers pass move-only frame handles
// whose lifetime is managed by the relevant D3D backend.
template <typename T>
class LatestFrameQueue final {
public:
    explicit LatestFrameQueue(std::size_t capacity)
        : capacity_(capacity) {
        if (capacity_ == 0) {
            throw std::invalid_argument("Frame queue capacity must be positive.");
        }
    }

    LatestFrameQueue(const LatestFrameQueue&) = delete;
    LatestFrameQueue& operator=(const LatestFrameQueue&) = delete;

    [[nodiscard]] bool push(T value) {
        {
            std::lock_guard lock(mutex_);
            if (closed_) {
                return false;
            }
            if (queue_.size() == capacity_) {
                queue_.pop_front();
                ++dropped_frames_;
            }
            queue_.push_back(std::move(value));
        }
        ready_.notify_one();
        return true;
    }

    [[nodiscard]] std::optional<T> try_pop() {
        std::lock_guard lock(mutex_);
        if (queue_.empty()) {
            return std::nullopt;
        }
        T value = std::move(queue_.front());
        queue_.pop_front();
        return value;
    }

    [[nodiscard]] std::optional<T> wait_pop() {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) {
            return std::nullopt;
        }
        T value = std::move(queue_.front());
        queue_.pop_front();
        return value;
    }

    void close() noexcept {
        {
            std::lock_guard lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

    [[nodiscard]] std::size_t size() const noexcept {
        std::lock_guard lock(mutex_);
        return queue_.size();
    }

    [[nodiscard]] std::uint64_t dropped_frames() const noexcept {
        std::lock_guard lock(mutex_);
        return dropped_frames_;
    }

    [[nodiscard]] bool is_closed() const noexcept {
        std::lock_guard lock(mutex_);
        return closed_;
    }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<T> queue_;
    std::uint64_t dropped_frames_{0};
    bool closed_{false};
};

} // namespace aiu1
