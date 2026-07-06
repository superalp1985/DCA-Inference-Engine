/**
 * 流式输出管理器
 *
 * 基于chunk-based processing的流式输出实现
 * 参考资源：
 * - https://github.com/apache/arrow/issues/16143
 * - https://codereview.stackexchange.com/questions/263157/c-lock-free-mpmc-ring-buffer-in-c20
 * - https://libevent.org/libevent-book/Ref7_evbuffer.html
 */

#pragma once

#include <functional>
#include <string>
#include <memory>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace dca {
namespace streaming {

// ==================== 流式配置 ====================

/**
 * @brief 流式输出配置
 */
struct StreamConfig {
    size_t chunk_size = 64;           // 每个chunk的大小（字符数）
    size_t buffer_capacity = 1024;    // 缓冲区容量
    bool flush_on_newline = true;     // 遇到换行符时刷新
    bool auto_flush = false;          // 自动刷新（定时）
    int flush_interval_ms = 100;      // 自动刷新间隔
};

/**
 * @brief 流式回调类型
 */
using StreamCallback = std::function<void(const std::string& chunk, bool is_last)>;

// ==================== 输出块 ====================

/**
 * @brief 输出块
 */
struct OutputChunk {
    std::string data;
    bool is_last = false;

    OutputChunk() = default;
    OutputChunk(const std::string& text, bool last = false)
        : data(text), is_last(last) {}
};

// ==================== 流式缓冲区 ====================

/**
 * @brief 流式缓冲区
 *
 * 线程安全的缓冲区实现
 */
class StreamBuffer {
private:
    std::queue<OutputChunk> chunks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::atomic<bool> closed_{false};

public:
    /**
     * @brief 添加块
     */
    void Push(const OutputChunk& chunk) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            chunks_.push(chunk);
        }
        cv_.notify_one();
    }

    /**
     * @brief 尝试弹出块
     */
    bool TryPop(OutputChunk& chunk) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (chunks_.empty()) {
            return false;
        }
        chunk = chunks_.front();
        chunks_.pop();
        return true;
    }

    /**
     * @brief 等待并弹出块
     */
    OutputChunk Pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] {
            return !chunks_.empty() || closed_.load();
        });

        if (chunks_.empty() && closed_.load()) {
            return OutputChunk("", true);  // EOF
        }

        OutputChunk chunk = chunks_.front();
        chunks_.pop();
        return chunk;
    }

    /**
     * @brief 关闭缓冲区
     */
    void Close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_.store(true);
        }
        cv_.notify_all();
    }

    /**
     * @brief 检查是否关闭
     */
    bool IsClosed() const {
        return closed_.load();
    }

    /**
     * @brief 获取待处理块数
     */
    size_t PendingChunks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return chunks_.size();
    }
};

// ==================== 流式输出管理器 ====================

/**
 * @brief 流式输出管理器
 *
 * 管理流式文本生成和回调
 */
class StreamManager {
private:
    StreamConfig config_;
    StreamCallback callback_;

    std::string buffer_;
    std::unique_ptr<StreamBuffer> stream_buffer_;
    std::mutex buffer_mutex_;

    std::atomic<bool> streaming_active_{false};

public:
    StreamManager(const StreamConfig& config = StreamConfig{},
                  StreamCallback callback = nullptr)
        : config_(config)
        , callback_(callback)
        , stream_buffer_(std::make_unique<StreamBuffer>()) {}

    ~StreamManager() {
        StopStreaming();
    }

    /**
     * @brief 开始流式输出
     */
    void StartStreaming() {
        streaming_active_.store(true);
    }

    /**
     * @brief 停止流式输出
     */
    void StopStreaming() {
        streaming_active_.store(false);
        // 刷新剩余内容
        if (!buffer_.empty()) {
            Flush(true);  // 强制刷新
        }
        if (stream_buffer_) {
            stream_buffer_->Close();
        }
    }

    /**
     * @brief 添加文本
     */
    void AddText(const std::string& text) {
        if (!streaming_active_.load()) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(buffer_mutex_);
            buffer_ += text;
        }

        // 检查是否需要刷新
        if (config_.flush_on_newline && text.find('\n') != std::string::npos) {
            Flush();
        } else if (buffer_.size() >= config_.chunk_size) {
            Flush();
        }
    }

    /**
     * @brief 刷新缓冲区
     */
    void Flush(bool force = false) {
        std::string to_flush;

        {
            std::lock_guard<std::mutex> lock(buffer_mutex_);
            if (buffer_.empty() || (!force && buffer_.size() < config_.chunk_size)) {
                return;
            }
            to_flush = buffer_;
            buffer_.clear();
        }

        if (callback_) {
            OutputChunk chunk(to_flush, false);
            stream_buffer_->Push(chunk);
            callback_(to_flush, false);
        }
    }

    /**
     * @brief 添加token（用于流式生成）
     */
    void AddToken(int token_id, const std::string& token_text) {
        AddText(token_text);
    }

    /**
     * @brief 标记结束
     */
    void MarkEnd() {
        Flush(true);  // 强制刷新剩余内容
        if (callback_) {
            callback_("", true);  // 通知结束
        }
        if (stream_buffer_) {
            stream_buffer_->Push(OutputChunk("", true));
        }
        StopStreaming();
    }

    /**
     * @brief 获取缓冲区大小
     */
    size_t GetBufferSize() const {
        std::lock_guard<std::mutex> lock(buffer_mutex_);
        return buffer_.size();
    }

    /**
     * @brief 检查是否活跃
     */
    bool IsActive() const {
        return streaming_active_.load();
    }
};

// ==================== 流式生成器 ====================

/**
 * @brief 流式文本生成器
 *
 * 提供高层接口用于流式文本生成
 */
class StreamingGenerator {
private:
    StreamConfig stream_config_;
    std::unique_ptr<StreamManager> stream_manager_;

public:
    using ChunkCallback = std::function<void(const std::string&)>;

    StreamingGenerator(const StreamConfig& config = StreamConfig{})
        : stream_config_(config)
        , stream_manager_(std::make_unique<StreamManager>(
            config_,
            [this](const std::string& chunk, bool is_last) {
                if (on_chunk_callback_) {
                    on_chunk_callback_(chunk);
                }
            }
          )) {}

    /**
     * @brief 流式生成回调
     */
    ChunkCallback on_chunk_callback_;

    /**
     * @brief 生成文本（流式）
     */
    template<typename GenerateFunc>
    std::string GenerateStream(
        GenerateFunc generate_func,
        const std::string& prompt,
        int max_tokens) {

        std::string full_output;
        stream_manager_->StartStreaming();

        // 生成函数应该调用stream_manager_->AddToken()
        generate_func(prompt, max_tokens, [this](int token_id, const std::string& text) {
            stream_manager_->AddToken(token_id, text);
        });

        stream_manager_->MarkEnd();
        return full_output;
    }

    /**
     * @brief 获取流管理器
     */
    StreamManager* GetStreamManager() {
        return stream_manager_.get();
    }
};

} // namespace streaming
} // namespace dca