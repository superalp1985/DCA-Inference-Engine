/**
 * Attention机制实现
 *
 * 整数实现的Transformer注意力
 * 遵循DCA约束：所有运算使用定点数
 */

#include "attention.hpp"
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <cmath>

namespace dca {
namespace transformer {

// ==================== Attention ====================

Attention::Attention(
    const Config& config,
    const std::vector<std::vector<int8_t>>& qkv_weights,
    const std::vector<int8_t>& o_weight,
    const std::vector<core::QuantParams>& qkv_scales,
    const core::QuantParams& o_scale)
    : config_(config) {

    if (config.hidden_size <= 0 ||
        config.num_heads <= 0 ||
        config.num_kv_heads <= 0 ||
        config.head_dim <= 0) {
        throw std::invalid_argument("Invalid attention config");
    }

    // 复制权重
    qkv_weights_ = qkv_weights;
    o_weight_ = o_weight;
    qkv_scales_ = qkv_scales;
    o_scale_ = o_scale;

    // 初始化RoPE
    rope_ = std::make_unique<RoPE>(config.head_dim, config.rope_theta);

    // 初始化Softmax
    softmax_ = std::make_unique<DiscreteSoftmax>();
}

void Attention::SetKVCache(std::shared_ptr<KVCache> cache) {
    kv_cache_ = cache;
}

std::vector<int16_t> Attention::Forward(
    const std::vector<int16_t>& hidden_states,
    int64_t start_pos,
    int64_t seq_len) {
    (void)seq_len;

    // 输入验证
    if (hidden_states.size() != static_cast<size_t>(config_.hidden_size)) {
        throw std::invalid_argument("Input size mismatch");
    }

    // 阶段1：QKV投影
    auto qkv = QKVProjection(hidden_states);

    // 分离Q、K、V
    int64_t q_size = config_.num_heads * config_.head_dim;
    int64_t kv_size = config_.num_kv_heads * config_.head_dim;

    std::vector<int16_t> q(qkv.begin(), qkv.begin() + q_size);
    std::vector<int16_t> k(qkv.begin() + q_size, qkv.begin() + q_size + kv_size);
    std::vector<int16_t> v(qkv.begin() + q_size + kv_size, qkv.end());

    // 阶段2：按head应用RoPE。GQA下query头数可能多于KV头数。
    for (int64_t head = 0; head < config_.num_heads; ++head) {
        std::vector<core::Int16_16> q_head(config_.head_dim), k_dummy(config_.head_dim);
        for (int64_t i = 0; i < config_.head_dim; ++i) {
            q_head[i].value = static_cast<int32_t>(q[head * config_.head_dim + i]) << 8;
            k_dummy[i].value = 0;
        }
        rope_->Apply(start_pos, q_head, k_dummy);
        for (int64_t i = 0; i < config_.head_dim; ++i) {
            q[head * config_.head_dim + i] = static_cast<int16_t>(
                std::clamp<int32_t>(q_head[i].value >> 8, INT16_MIN, INT16_MAX));
        }
    }

    for (int64_t head = 0; head < config_.num_kv_heads; ++head) {
        std::vector<core::Int16_16> q_dummy(config_.head_dim), k_head(config_.head_dim);
        for (int64_t i = 0; i < config_.head_dim; ++i) {
            q_dummy[i].value = 0;
            k_head[i].value = static_cast<int32_t>(k[head * config_.head_dim + i]) << 8;
        }
        rope_->Apply(start_pos, q_dummy, k_head);
        for (int64_t i = 0; i < config_.head_dim; ++i) {
            k[head * config_.head_dim + i] = static_cast<int16_t>(
                std::clamp<int32_t>(k_head[i].value >> 8, INT16_MIN, INT16_MAX));
        }
    }

    // 阶段3：更新KV cache
    std::vector<int8_t> k_int8(k.size()), v_int8(v.size());
    for (size_t i = 0; i < k.size(); ++i) {
        k_int8[i] = static_cast<int8_t>(std::clamp<int32_t>(k[i] / 256, -128, 127));
    }
    for (size_t i = 0; i < v.size(); ++i) {
        v_int8[i] = static_cast<int8_t>(std::clamp<int32_t>(v[i] / 256, -128, 127));
    }

    if (kv_cache_) {
        for (int64_t head = 0; head < config_.num_kv_heads; ++head) {
            const auto begin = static_cast<size_t>(head * config_.head_dim);
            const auto end = static_cast<size_t>((head + 1) * config_.head_dim);
            kv_cache_->Update(
                0,
                static_cast<int>(head),
                std::vector<int8_t>(k_int8.begin() + begin, k_int8.begin() + end),
                std::vector<int8_t>(v_int8.begin() + begin, v_int8.begin() + end));
        }
    }

    // 阶段4：计算注意力分数
    const int64_t attn_seq_len = 1;
    auto attn_scores = ComputeAttentionScores(q, k_int8, attn_seq_len);
    auto attn_weights = softmax_->Compute(attn_scores);

    // 阶段5：聚合value
    auto output = AggregateValues(attn_weights, v_int8);

    return output;
}

std::vector<int16_t> Attention::QKVProjection(const std::vector<int16_t>& input) {
    // QKV投影矩阵乘法
    // 输入: [hidden_size]
    // 输出: [num_heads + 2*num_kv_heads] * head_dim

    int64_t output_size = (config_.num_heads + 2 * config_.num_kv_heads) * config_.head_dim;
    int64_t q_size = config_.num_heads * config_.head_dim;
    int64_t kv_size = config_.num_kv_heads * config_.head_dim;
    std::vector<int16_t> output(output_size, 0);

    if (qkv_weights_.size() >= 3) {
        auto project = [&](const std::vector<int8_t>& w,
                           const core::QuantParams& scale,
                           int64_t offset,
                           int64_t size) {
            if (w.empty()) return;
            auto y = LinearProjection(input, w, scale, size);
            std::copy(y.begin(), y.end(), output.begin() + offset);
        };
        project(qkv_weights_[0], qkv_scales_.size() > 0 ? qkv_scales_[0] : core::QuantParams{},
                0, q_size);
        project(qkv_weights_[1], qkv_scales_.size() > 1 ? qkv_scales_[1] : core::QuantParams{},
                q_size, kv_size);
        project(qkv_weights_[2], qkv_scales_.size() > 2 ? qkv_scales_[2] : core::QuantParams{},
                q_size + kv_size, kv_size);
    } else if (qkv_weights_.size() == 1 && !qkv_weights_[0].empty()) {
        auto y = LinearProjection(input, qkv_weights_[0], core::QuantParams{}, output_size);
        std::copy(y.begin(), y.end(), output.begin());
    }

    return output;
}

std::vector<int32_t> Attention::ComputeAttentionScores(
    const std::vector<int16_t>& query,
    const std::vector<int8_t>& keys,
    int64_t seq_len) {

    // 计算注意力分数：Q * K^T / sqrt(d_k)
    int64_t num_heads = config_.num_heads;
    int64_t head_dim = config_.head_dim;

    std::vector<int32_t> scores(num_heads * seq_len, 0);

    // 对每个head计算注意力分数
    for (int64_t head = 0; head < num_heads; ++head) {
        // 获取当前head的query
        const int16_t* q_head = &query[head * head_dim];

        // 计算与所有key的点积
        for (int64_t pos = 0; pos < seq_len; ++pos) {
            const int8_t* k_pos = &keys[pos * head_dim];

            // 点积计算
            int32_t dot = 0;
            for (int64_t i = 0; i < head_dim; ++i) {
                dot += q_head[i] * k_pos[i];
            }

            int32_t scale_q8 = static_cast<int32_t>(std::round(
                256.0 / std::sqrt(static_cast<double>(head_dim))));
            int32_t scaled = static_cast<int32_t>((static_cast<int64_t>(dot) * scale_q8) >> 8);

            scores[head * seq_len + pos] = scaled;
        }
    }

    return scores;
}

std::vector<int16_t> Attention::AggregateValues(
    const std::vector<int32_t>& attn_weights_q16,
    const std::vector<int8_t>& values) {

    // 根据注意力权重聚合value
    int64_t num_heads = config_.num_heads;
    int64_t head_dim = config_.head_dim;
    int64_t seq_len = attn_weights_q16.size() / num_heads;

    std::vector<int16_t> output(num_heads * head_dim, 0);

    // 对每个head聚合value
    for (int64_t head = 0; head < num_heads; ++head) {
        for (int64_t i = 0; i < head_dim; ++i) {
            int32_t sum = 0;
            int64_t weight_sum = 0;

            // 累加所有位置的value
            for (int64_t pos = 0; pos < seq_len; ++pos) {
                int32_t weight = attn_weights_q16[head * seq_len + pos];
                int8_t val = values[pos * head_dim + i];

                sum += weight * val;
                weight_sum += weight;
            }

            // 归一化
            if (weight_sum != 0) {
                const int32_t normalized = static_cast<int32_t>(sum / weight_sum);
                output[static_cast<size_t>(head * head_dim + i)] = static_cast<int16_t>(
                    std::clamp<int32_t>(normalized, INT16_MIN, INT16_MAX));
            }
        }
    }

    return output;
}

std::vector<int16_t> Attention::LinearProjection(
    const std::vector<int16_t>& input,
    const std::vector<int8_t>& weights,
    const core::QuantParams& scale,
    int64_t output_size) {
    std::vector<int16_t> output(static_cast<size_t>(output_size), 0);
    if (weights.size() < static_cast<size_t>(output_size * config_.hidden_size)) {
        return output;
    }

    const int32_t s = std::max<int32_t>(scale.scale, 1);
    for (int64_t o = 0; o < output_size; ++o) {
        int64_t acc = 0;
        for (int64_t i = 0; i < config_.hidden_size; ++i) {
            acc += static_cast<int32_t>(input[static_cast<size_t>(i)]) *
                   static_cast<int32_t>(weights[static_cast<size_t>(o * config_.hidden_size + i)]);
        }
        acc /= s;
        output[static_cast<size_t>(o)] =
            static_cast<int16_t>(std::clamp<int64_t>(acc, INT16_MIN, INT16_MAX));
    }
    return output;
}

} // namespace transformer
} // namespace dca
