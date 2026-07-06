/**
 * 内存池分配器
 *
 * 参考：https://www.linkedin.com/posts/divya-mehta-754248128_cplusplus-ai-deeplearning-activity-7392390313509601282-45TK
 * 减少10-20%的分配开销
 */

#pragma once

#include <memory>
#include <vector>
#include <mutex>

namespace dca {
namespace memory {

template<typename T>
class MemoryPool {
    std::vector<T*> pool_;
    std::mutex mutex_;
    size_t max_size_;
    size_t current_size_;

public:
    MemoryPool(size_t max_size = 1024)
        : max_size_(max_size), current_size_(0) {}

    ~MemoryPool() {
        Clear();
    }

    T* Allocate() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!pool_.empty()) {
            T* ptr = pool_.back();
            pool_.pop_back();
            current_size_--;
            return ptr;
        }
        return new T();
    }

    void Deallocate(T* ptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (current_size_ < max_size_) {
            pool_.push_back(ptr);
            current_size_++;
        } else {
            delete ptr;
        }
    }

    void Clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (T* ptr : pool_) {
            delete ptr;
        }
        pool_.clear();
        current_size_ = 0;
    }
};

} // namespace memory
} // namespace dca