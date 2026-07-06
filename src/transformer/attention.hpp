#pragma once

#include "discrete_softmax.hpp"
#include "../dca_core/dca_ops.hpp"
#include <vector>
#include <memory>
#include <functional>

namespace dca {
namespace transformer {

/**
 * @brief RoPE位置编码
 *
 * Rotary Position Embedding - 整数实现
 * 符合DCA第8部分"离散微分几何"的旋转思想
 */
class RoPE {
    int64_t head_dim_;
    double theta_;

    // 预计算的正弦/余弦表（定点格式）
    std::vector<std::pair<int16_t, int16_t>> cos_sin_table_;

public:
    explicit RoPE(int64_t head_dim, double theta = 10000.0);
    ~RoPE() = default;

    // 应用RoPE到query和key
    // 输入/输出都是Q16.16格式
    void Apply(
        int64_t position,
        std::vector<core::Int16_16>& q,
        std::vector<core::Int16_16>& k) const;

private:
    // 初始化cos/sin表
    void InitCosSinTable();
};

/**
 * @brief KV Cache
 *
 * 存储key和value的缓存，支持整数存储
 */
class KVCache {
public:
    // 配置
    struct Config {
        int64_t num_layers;
        int64_t num_kv_heads;
        int64_t head_dim;
        int64_t max_seq_len;
        bool use_quantization = false;  // 是否量化KV
    };

private:
    Config config_;

    // KV存储（int8格式）
    struct KVStorage {
        std::vector<std::vector<int8_t>> keys;   // [num_kv_heads, seq_len * head_dim]
        std::vector<std::vector<int8_t>> values; // [num_kv_heads, seq_len * head_dim]
        int64_t current_len;
    };

    std::vector<KVStorage> layer_kv_;  // [num_layers]

    // 量化参数（如果使用量化）
    struct QuantParams {
        int8_t key_scale;
        int8_t value_scale;
    };
    std::vector<QuantParams> quant_params_;

public:
    explicit KVCache(const Config& config);
    ~KVCache() = default;

    // 获取KV
    const std::vector<int8_t>& GetKeys(int layer_idx, int head_idx) const;
    const std::vector<int8_t>& GetValues(int layer_idx, int head_idx) const;

    // 更新KV
    void Update(
        int layer_idx,
        int head_idx,
        const std::vector<int8_t>& new_keys,
        const std::vector<int8_t>& new_values);

    // 获取当前序列长度
    int64_t GetSeqLen() const { return layer_kv_[0].current_len; }

    // 清空缓存
    void Clear();

    // 获取内存使用
    size_t GetMemoryUsage() const;
};

/**
 * @brief 注意力机制
 *
 * 整数实现的Transformer注意力
 */
class Attention {
public:
    // 配置
    struct Config {
        int64_t hidden_size;
        int64_t num_heads;
        int64_t num_kv_heads;  // GQA
        int64_t head_dim;
        double rope_theta;
    };

private:
    Config config_;
    std::shared_ptr<KVCache> kv_cache_;
    std::unique_ptr<RoPE> rope_;
    std::unique_ptr<DiscreteSoftmax> softmax_;

    // QKV权重（量化格式）
    std::vector<std::vector<int8_t>> qkv_weights_;  // [3, hidden_size, hidden_size]
    std::vector<int8_t> o_weight_;                 // [hidden_size, hidden_size]

    // 量化参数
    std::vector<core::QuantParams> qkv_scales_;
    core::QuantParams o_scale_;

public:
    explicit Attention(
        const Config& config,
        const std::vector<std::vector<int8_t>>& qkv_weights,
        const std::vector<int8_t>& o_weight,
        const std::vector<core::QuantParams>& qkv_scales,
        const core::QuantParams& o_scale);

    ~Attention() = default;

    // 前向传播
    // 输入：hidden_states (int16_t, Q8.8格式)
    // 输出：output (int16_t, Q8.8格式)
    std::vector<int16_t> Forward(
        const std::vector<int16_t>& hidden_states,
        int64_t start_pos,
        int64_t seq_len);

    // 设置KV cache
    void SetKVCache(std::shared_ptr<KVCache> cache);

private:
    // QKV投影
    std::vector<int16_t> QKVProjection(const std::vector<int16_t>& input);

    // 计算注意力分数
    std::vector<int32_t> ComputeAttentionScores(
        const std::vector<int16_t>& query,
        const std::vector<int8_t>& keys,
        int64_t seq_len);

    // 聚合value
    std::vector<int16_t> AggregateValues(
        const std::vector<int32_t>& attn_weights_q16,
        const std::vector<int8_t>& values);

    std::vector<int16_t> LinearProjection(
        const std::vector<int16_t>& input,
        const std::vector<int8_t>& weights,
        const core::QuantParams& scale,
        int64_t output_size);
};

/**
 * @brief FFN (Feed-Forward Network)
 *
 * 整数实现的FFN层
 */
class FFN {
public:
    // 配置
    struct Config {
        int64_t hidden_size;
        int64_t intermediate_size;
    };

private:
    Config config_;

    // 权重（量化格式）
    std::vector<int8_t> gate_weights_;   // [intermediate_size, hidden_size]
    std::vector<int8_t> up_weights_;    // [intermediate_size, hidden_size]
    std::vector<int8_t> down_weights_;  // [hidden_size, intermediate_size]

    // 量化参数
    core::QuantParams gate_scale_;
    core::QuantParams up_scale_;
    core::QuantParams down_scale_;

public:
    explicit FFN(
        const Config& config,
        const std::vector<int8_t>& gate_weights,
        const std::vector<int8_t>& up_weights,
        const std::vector<int8_t>& down_weights,
        const core::QuantParams& gate_scale,
        const core::QuantParams& up_scale,
        const core::QuantParams& down_scale);

    ~FFN() = default;

    // 前向传播
    // 输入：hidden_states (int16_t, Q8.8格式)
    // 输出：output (int16_t, Q8.8格式)
    std::vector<int16_t> Forward(const std::vector<int16_t>& input);

private:
    std::vector<int16_t> LinearProjection(
        const std::vector<int16_t>& input,
        const std::vector<int8_t>& weights,
        const core::QuantParams& scale);

    // SiLU激活（整数近似）
    std::vector<int16_t> SiLU(const std::vector<int16_t>& input);
};

/**
 * @brief RMSNorm
 *
 * 整数实现的RMS归一化
 */
class RMSNorm {
    core::IntegerRMSNorm norm_;

public:
    explicit RMSNorm(int32_t scale = 0x100, float eps = 1e-6f);
    ~RMSNorm() = default;

    // 前向传播
    std::vector<core::Int16_16> Forward(const std::vector<core::Int16_16>& input);
};

/**
 * @brief Transformer Block
 *
 * 完整的Transformer层
 */
class TransformerBlock {
    std::unique_ptr<Attention> attn_;
    std::unique_ptr<FFN> ffn_;
    std::unique_ptr<RMSNorm> attn_norm_;
    std::unique_ptr<RMSNorm> ffn_norm_;

public:
    explicit TransformerBlock(
        std::unique_ptr<Attention> attn,
        std::unique_ptr<FFN> ffn,
        std::unique_ptr<RMSNorm> attn_norm,
        std::unique_ptr<RMSNorm> ffn_norm);

    ~TransformerBlock() = default;

    // 前向传播
    std::vector<int16_t> Forward(
        const std::vector<int16_t>& hidden_states,
        int64_t start_pos,
        int64_t seq_len);
};

} // namespace transformer
} // namespace dca
