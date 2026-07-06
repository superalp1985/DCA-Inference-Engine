#pragma once

#include "rope.hpp"
#include "discrete_softmax.hpp"
#include "kv_cache_quant.hpp"
#include "../dca_core/dca_ops.hpp"
#include <vector>
#include <memory>

namespace dca {
namespace transformer {

/**
 * @brief 多头注意力机制（整数实现）
 *
 * 符合DCA第9部分"离散动力系统与整数AI运算"
 * 符合DCA第22部分"有限维算子代数"
 */
class MultiHeadAttention {
public:
    struct Config {
        int64_t hidden_size;
        int64_t num_heads;
        int64_t num_kv_heads;  // GQA
        int64_t head_dim;
        double rope_theta;
    };

private:
    Config config_;
    std::shared_ptr<KVCacheManager> kv_cache_;
    std::unique_ptr<DiscreteSoftmax> softmax_;
    std::unique_ptr<FixedPointRoPE> rope_;

    // QKV权重（量化格式）
    std::vector<std::vector<int8_t>> q_weights_;  // [num_heads, head_dim, hidden_size]
    std::vector<std::vector<int8_t>> k_weights_;  // [num_kv_heads, head_dim, hidden_size]
    std::vector<std::vector<int8_t>> v_weights_;  // [num_kv_heads, head_dim, hidden_size]
    std::vector<std::vector<int8_t>> o_weights_;  // [num_heads, hidden_size, head_dim]

    // 量化参数
    std::vector<core::QuantParams> q_scales_;
    std::vector<core::QuantParams> k_scales_;
    std::vector<core::QuantParams> v_scales_;
    std::vector<core::QuantParams> o_scales_;

public:
    explicit MultiHeadAttention(const Config& config)
        : config_(config) {

        // 初始化RoPE
        rope_ = std::make_unique<FixedPointRoPE>(
            config_.head_dim,
            config_.rope_theta,
            262144);

        // 初始化Softmax
        softmax_ = std::make_unique<DiscreteSoftmax>();

        // 初始化KV Cache
        KVCacheManager::Config kv_config{
            .num_layers = 1,
            .num_kv_heads = config_.num_kv_heads,
            .head_dim = config_.head_dim,
            .max_seq_len = 262144,
            .precision = KVPrecision::INT8,
            .enable_outlier_detection = true
        };
        kv_cache_ = std::make_shared<KVCacheManager>(kv_config);
    }

    // 前向传播
    std::vector<int16_t> Forward(
        const std::vector<int16_t>& hidden_states,
        int64_t start_pos,
        int64_t seq_len) {

        // 1. QKV投影
        auto queries = ProjectToQ(hidden_states);
        auto keys = ProjectToK(hidden_states);
        auto values = ProjectToV(hidden_states);

        // 2. 应用RoPE
        for (int64_t pos = 0; pos < seq_len; ++pos) {
            rope_->ApplyToQuery(start_pos + pos, queries[pos]);
            rope_->ApplyToKey(start_pos + pos, keys[pos]);
        }

        // 3. 更新KV Cache
        for (int64_t head = 0; head < config_.num_kv_heads; ++head) {
            kv_cache_->Update(0, head, keys[head], values[head]);
        }

        // 4. 计算注意力分数
        auto attn_weights = ComputeAttentionScores(queries, keys, seq_len);

        // 5. 聚合values
        auto output = AggregateValues(attn_weights, values);

        // 6. 输出投影
        return ProjectOutput(output);
    }

private:
    std::vector<std::vector<int32_t>> ProjectToQ(const std::vector<int16_t>& input) {
        std::vector<std::vector<int32_t>> queries(config_.num_heads);

        for (int64_t head = 0; head < config_.num_heads; ++head) {
            queries[head].resize(config_.head_dim);

            for (int64_t d = 0; d < config_.head_dim; ++d) {
                int64_t dot = 0;
                for (size_t i = 0; i < input.size(); ++i) {
                    dot += (input[i] * q_weights_[head][d * config_.hidden_size + i]) >> 8;
                }
                queries[head][d] = dot;
            }
        }

        return queries;
    }

    std::vector<std::vector<int32_t>> ProjectToK(const std::vector<int16_t>& input) {
        std::vector<std::vector<int32_t>> keys(config_.num_kv_heads);

        for (int64_t head = 0; head < config_.num_kv_heads; ++head) {
            keys[head].resize(config_.head_dim);

            for (int64_t d = 0; d < config_.head_dim; ++d) {
                int64_t dot = 0;
                for (size_t i = 0; i < input.size(); ++i) {
                    dot += (input[i] * k_weights_[head][d * config_.hidden_size + i]) >> 8;
                }
                keys[head][d] = dot;
            }
        }

        return keys;
    }

    std::vector<std::vector<int16_t>> ProjectToV(const std::vector<int16_t>& input) {
        std::vector<std::vector<int16_t>> values(config_.num_kv_heads);

        for (int64_t head = 0; head < config_.num_kv_heads; ++head) {
            values[head].resize(config_.head_dim);

            for (int64_t d = 0; d < config_.head_dim; ++d) {
                int64_t dot = 0;
                for (size_t i = 0; i < input.size(); ++i) {
                    dot += (input[i] * v_weights_[head][d * config_.hidden_size + i]) >> 8;
                }
                values[head][d] = static_cast<int16_t>(dot >> 8);
            }
        }

        return values;
    }

    std::vector<std::vector<int16_t>> ComputeAttentionScores(
        const std::vector<std::vector<int32_t>>& queries,
        const std::vector<std::vector<int32_t>>& keys,
        int64_t seq_len) {

        std::vector<std::vector<int16_t>> attn_weights(config_.num_heads);

        for (int64_t head = 0; head < config_.num_heads; ++head) {
            // GQA：多个query head共享一个KV head
            int64_t kv_head = head % config_.num_kv_heads;

            // 计算query与cached keys的点积
            int64_t kv_len = kv_cache_->GetSeqLen(0, kv_head);
            std::vector<int32_t> scores(kv_len);

            for (int64_t t = 0; t < kv_len; ++t) {
                int64_t dot = 0;
                for (int64_t d = 0; d < config_.head_dim; ++d) {
                    dot += queries[head][d] * keys[kv_head][d];
                }
                scores[t] = dot;
            }

            // Softmax
            attn_weights[head] = softmax_->Compute(scores);
        }

        return attn_weights;
    }

    std::vector<int16_t> AggregateValues(
        const std::vector<std::vector<int16_t>>& attn_weights,
        const std::vector<std::vector<int16_t>>& values) {

        std::vector<int16_t> output(config_.hidden_size);

        for (int64_t head = 0; head < config_.num_heads; ++head) {
            int64_t kv_head = head % config_.num_kv_heads;

            for (int64_t d = 0; d < config_.head_dim; ++d) {
                int64_t sum = 0;
                int64_t kv_len = attn_weights[head].size();

                for (int64_t t = 0; t < kv_len; ++t) {
                    sum += (attn_weights[head][t] * values[kv_head][d]) >> 16;
                }

                output[head * config_.head_dim + d] += static_cast<int16_t>(sum);
            }
        }

        return output;
    }

    std::vector<int16_t> ProjectOutput(const std::vector<int16_t>& input) {
        std::vector<int16_t> output(config_.hidden_size);

        for (size_t i = 0; i < output.size(); ++i) {
            int64_t dot = 0;
            for (size_t j = 0; j < input.size(); ++j) {
                dot += (input[j] * o_weights_[i * input.size() + j]) >> 8;
            }
            output[i] = static_cast<int16_t>(dot >> 8);
        }

        return output;
    }
};

} // namespace transformer
} // namespace dca