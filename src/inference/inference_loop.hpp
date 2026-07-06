/**
 * 自回归推理循环
 *
 * 基于prefill/decode分离的优化实现
 * 参考：
 * - https://www.weka.io/learn/ai-ml/prefill-and-decode/
 * - https://jarvislabs.ai/blog/vllm-sglang-trtllm-comparison
 */

#pragma once

#include <functional>
#include <vector>
#include <string>
#include <memory>

namespace dca {
namespace inference {

// ==================== 推理阶段 ====================

enum class InferencePhase {
    PREFILL,   // 处理输入序列（并行）
    DECODE     // 生成输出（自回归）
};

// ==================== 推理循环状态 ====================

struct LoopState {
    InferencePhase phase;
    int64_t seq_len;
    int64_t generated_tokens;
    std::vector<int> input_ids;
    std::vector<int> output_ids;
    bool is_finished;
};

// ==================== 推理循环配置 ====================

struct LoopConfig {
    int max_tokens = 100;
    float temperature = 0.7f;
    int top_k = 40;
    float top_p = 0.9f;
    bool use_kv_cache = true;
    bool use_streaming = false;
};

// ==================== 回调类型 ====================

using PrefillCallback = std::function<void(const std::vector<int>& input_ids)>;
using DecodeCallback = std::function<void(int token_id, const std::string& token_text)>;
using PhaseCallback = std::function<void(InferencePhase phase)>;

// ==================== 推理循环类 ====================

class InferenceLoop {
public:
    explicit InferenceLoop(const LoopConfig& config);

    /**
     * @brief 运行推理循环
     */
    std::string Run(const std::string& prompt);

    /**
     * @brief 流式运行
     */
    void RunStream(const std::string& prompt, DecodeCallback callback);

    /**
     * @brief 设置Prefill回调
     */
    void SetPrefillCallback(PrefillCallback callback);

    /**
     * @brief 设置Phase回调
     */
    void SetPhaseCallback(PhaseCallback callback);

    /**
     * @brief 获取状态
     */
    const LoopState& GetState() const;

    /**
     * @brief 停止推理
     */
    void Stop();

private:
    LoopConfig config_;
    LoopState state_;
    PrefillCallback prefill_callback_;
    DecodeCallback decode_callback_;
    PhaseCallback phase_callback_;
    std::atomic<bool> should_stop_;

    /**
     * @brief Prefill阶段
     */
    void PrefillPhase(const std::string& prompt);

    /**
     * @brief Decode阶段
     */
    void DecodePhase();

    /**
     * @brief 生成单个token
     */
    int GenerateToken();

    /**
     * @brief 检查停止条件
     */
    bool ShouldStop();
};

} // namespace inference
} // namespace dca