#pragma once

#include "../gguf_reader/gguf.hpp"
#include "attention.hpp"
#include <vector>
#include <memory>
#include <string>

namespace dca {
namespace model {

/**
 * @brief Qwen3.5-2B模型
 *
 * 整数实现的Qwen3.5-2B推理引擎
 */
class Qwen3_5 {
public:
    // 配置
    struct Config {
        std::string model_path;
        int64_t max_seq_len = 262144;  // 256K
        int64_t context_len = 128000;  // 128K默认上下文
    };

    // 生成配置
    struct GenerationConfig {
        int max_tokens = 100;
        float temperature = 0.7f;
        int top_k = 40;
        float top_p = 0.9f;
        int seed = -1;  // -1表示随机
        bool echo = false;
    };

    // 生成结果
    struct GenerationResult {
        std::string text;
        std::vector<int> token_ids;
        float perplexity;
        int num_tokens;
    };

private:
    Config config_;
    gguf::QwenConfig model_config_;

    // 模型组件
    std::vector<std::unique_ptr<transformer::TransformerBlock>> layers_;
    std::unique_ptr<transformer::RMSNorm> input_norm_;
    std::unique_ptr<transformer::RMSNorm> output_norm_;

    // 嵌入层
    std::vector<std::vector<int8_t>> token_embeddings_;  // [vocab_size, hidden_size]

    // 输出层
    std::vector<int8_t> lm_head_;  // [vocab_size, hidden_size]

    // KV Cache
    std::shared_ptr<transformer::KVCache> kv_cache_;

    // 量化参数
    std::vector<gguf::QuantParams> embedding_scales_;
    gguf::QuantParams lm_head_scale_;

    // 分词器
    std::unique_ptr<Tokenizer> tokenizer_;

    // 统计信息
    struct ModelStats {
        int64_t num_tokens_generated = 0;
        double avg_time_per_token = 0.0;
        double total_time = 0.0;
    };
    ModelStats stats_;

public:
    explicit Qwen3_5(const Config& config);
    ~Qwen3_5() = default;

    // 加载模型
    bool Load();

    // 文本生成
    GenerationResult Generate(
        const std::string& prompt,
        const GenerationConfig& config = {});

    // 批量生成
    std::vector<GenerationResult> GenerateBatch(
        const std::vector<std::string>& prompts,
        const GenerationConfig& config = {});

    // 流式生成
    using StreamCallback = std::function<void(const std::string&)>;
    void GenerateStream(
        const std::string& prompt,
        StreamCallback callback,
        const GenerationConfig& config = {});

    // 获取模型信息
    struct ModelInfo {
        std::string name;
        std::string version;
        int64_t num_parameters;
        int64_t context_length;
        int64_t vocab_size;
        int64_t num_layers;
    };
    ModelInfo GetInfo() const;

    // 获取统计信息
    const ModelStats& GetStats() const { return stats_; }

private:
    // 加载GGUF模型
    bool LoadGGUF(const std::string& path);

    // 初始化层
    void InitLayers(
        const gguf::GGUFReader& reader,
        const gguf::QwenConfig& config);

    // 前向传播（单层）
    std::vector<int16_t> ForwardLayer(
        const std::vector<int16_t>& input,
        int64_t layer_idx,
        int64_t start_pos,
        int64_t seq_len);

    // 采样
    int Sample(
        const std::vector<int32_t>& logits,
        const GenerationConfig& config);

    // Top-K采样
    int SampleTopK(
        const std::vector<int32_t>& logits,
        int k,
        float temperature);

    // Top-P（nucleus）采样
    int SampleTopP(
        const std::vector<int32_t>& logits,
        float p,
        float temperature);
};

/**
 * @brief 推理引擎
 *
 * 提供高级推理接口
 */
class InferenceEngine {
    std::unique_ptr<Qwen3_5> model_;

public:
    explicit InferenceEngine(const std::string& model_path);
    ~InferenceEngine() = default;

    // 推理
    Qwen3_5::GenerationResult Infer(
        const std::string& prompt,
        const Qwen3_5::GenerationConfig& config = {});

    // 批量推理
    std::vector<Qwen3_5::GenerationResult> InferBatch(
        const std::vector<std::string>& prompts,
        const Qwen3_5::GenerationConfig& config = {});

    // 获取模型
    Qwen3_5* GetModel() { return model_.get(); }
};

} // namespace model
} // namespace dca

// 主头文件
#include "model/qwen3_5.hpp"