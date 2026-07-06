/**
 * FFN (Feed-Forward Network) 实现
 *
 * 整数实现的FFN层
 * 遵循DCA约束：所有运算使用定点数
 */

#include "attention.hpp"
#include <stdexcept>
#include <algorithm>

namespace dca {
namespace transformer {

// ==================== FFN ====================

FFN::FFN(
    const Config& config,
    const std::vector<int8_t>& gate_weights,
    const std::vector<int8_t>& up_weights,
    const std::vector<int8_t>& down_weights,
    const core::QuantParams& gate_scale,
    const core::QuantParams& up_scale,
    const core::QuantParams& down_scale)
    : config_(config),
      gate_weights_(gate_weights),
      up_weights_(up_weights),
      down_weights_(down_weights),
      gate_scale_(gate_scale),
      up_scale_(up_scale),
      down_scale_(down_scale) {

    if (config.hidden_size <= 0 || config.intermediate_size <= 0) {
        throw std::invalid_argument("Invalid FFN config");
    }
}

std::vector<int16_t> FFN::Forward(const std::vector<int16_t>& input) {
    if (input.size() != static_cast<size_t>(config_.hidden_size)) {
        throw std::invalid_argument("Input size mismatch");
    }

    // FFN结构：up_proj * SiLU(gate_proj) -> down_proj

    // 阶段1：Gate投影
    auto gate = LinearProjection(input, gate_weights_, gate_scale_);

    // 阶段2：SiLU激活
    auto gate_activated = SiLU(gate);

    // 阶段3：Up投影
    auto up = LinearProjection(input, up_weights_, up_scale_);

    // 阶段4：逐元素相乘
    std::vector<int16_t> multiplied(up.size());
    for (size_t i = 0; i < up.size(); ++i) {
        // 使用定点数乘法
        int32_t product = static_cast<int32_t>(up[i]) * gate_activated[i];
        multiplied[i] = static_cast<int16_t>(product / 256);
    }

    // 阶段5：Down投影
    auto output = LinearProjection(multiplied, down_weights_, down_scale_);

    return output;
}

std::vector<int16_t> FFN::LinearProjection(
    const std::vector<int16_t>& input,
    const std::vector<int8_t>& weights,
    const core::QuantParams& scale) {

    // 简化的矩阵乘法实现
    // 输入: [hidden_size]
    // 权重: [output_size, hidden_size]
    // 输出: [output_size]

    int64_t hidden_size = static_cast<int64_t>(input.size());
    int64_t output_size = config_.intermediate_size;
    if (!weights.empty() && hidden_size > 0) {
        output_size = static_cast<int64_t>(weights.size()) / hidden_size;
    } else if (hidden_size == config_.intermediate_size) {
        output_size = config_.hidden_size;
    }

    std::vector<int16_t> output(output_size, 0);

    // 对每个输出元素
    for (int64_t i = 0; i < output_size; ++i) {
        int32_t sum = 0;

        // 点积
        for (int64_t j = 0; j < hidden_size; ++j) {
            int32_t weight_val = weights[i * hidden_size + j];
            int32_t input_val = input[j];

            // 应用量化缩放
            int32_t scaled = weight_val * input_val;
            sum += scaled;
        }

        // 应用缩放因子并归一化
        int32_t scaled_sum = (sum * scale.scale) / 256;
        output[i] = static_cast<int16_t>(std::clamp(
            scaled_sum,
            static_cast<int32_t>(INT16_MIN),
            static_cast<int32_t>(INT16_MAX)
        ));
    }

    return output;
}

std::vector<int16_t> FFN::SiLU(const std::vector<int16_t>& input) {
    // SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    // 使用分段线性近似

    std::vector<int16_t> output(input.size());

    for (size_t i = 0; i < input.size(); ++i) {
        int16_t x = input[i];

        // 计算sigmoid(x)的近似
        int16_t sigmoid_val;

        if (x > 127) {
            // 大正数：sigmoid接近1
            sigmoid_val = 32767;  // Q0.16格式的1.0
        } else if (x < -127) {
            // 大负数：sigmoid接近0
            sigmoid_val = 0;
        } else {
            // 中间范围：使用线性近似
            // sigmoid(x) ≈ 0.5 + 0.25*x (在[-2, 2]范围内)
            int32_t approx = 16384 + (x * 8192) / 100;  // 0.5 + 0.25*x *缩放因子
            sigmoid_val = static_cast<int16_t>(std::clamp(approx, 0, 32767));
        }

        // SiLU(x) = x * sigmoid(x)
        int32_t product = x * sigmoid_val;
        output[i] = static_cast<int16_t>(product / 256);
    }

    return output;
}

// ==================== RMSNorm ====================

RMSNorm::RMSNorm(int32_t scale, float eps)
    : norm_(scale, eps) {}

std::vector<core::Int16_16> RMSNorm::Forward(const std::vector<core::Int16_16>& input) {
    return norm_.Forward(input);
}

// ==================== TransformerBlock ====================

TransformerBlock::TransformerBlock(
    std::unique_ptr<Attention> attn,
    std::unique_ptr<FFN> ffn,
    std::unique_ptr<RMSNorm> attn_norm,
    std::unique_ptr<RMSNorm> ffn_norm)
    : attn_(std::move(attn)),
      ffn_(std::move(ffn)),
      attn_norm_(std::move(attn_norm)),
      ffn_norm_(std::move(ffn_norm)) {}

std::vector<int16_t> TransformerBlock::Forward(
    const std::vector<int16_t>& hidden_states,
    int64_t start_pos,
    int64_t seq_len) {

    // 阶段1：Attention前的RMSNorm
    std::vector<core::Int16_16> attn_input(hidden_states.size());
    for (size_t i = 0; i < hidden_states.size(); ++i) {
        attn_input[i].value = hidden_states[i];
    }
    auto attn_norm_output = attn_norm_->Forward(attn_input);

    // 转换回int16
    std::vector<int16_t> attn_input_int16(attn_norm_output.size());
    for (size_t i = 0; i < attn_norm_output.size(); ++i) {
        attn_input_int16[i] = static_cast<int16_t>(attn_norm_output[i].value / 256);
    }

    // 阶段2：Attention
    auto attn_output = attn_->Forward(attn_input_int16, start_pos, seq_len);

    // 残差连接
    std::vector<int16_t> residual1(hidden_states.size());
    for (size_t i = 0; i < hidden_states.size(); ++i) {
        residual1[i] = hidden_states[i] + attn_output[i];
    }

    // 阶段3：FFN前的RMSNorm
    std::vector<core::Int16_16> ffn_input(residual1.size());
    for (size_t i = 0; i < residual1.size(); ++i) {
        ffn_input[i].value = residual1[i];
    }
    auto ffn_norm_output = ffn_norm_->Forward(ffn_input);

    // 转换回int16
    std::vector<int16_t> ffn_input_int16(ffn_norm_output.size());
    for (size_t i = 0; i < ffn_norm_output.size(); ++i) {
        ffn_input_int16[i] = static_cast<int16_t>(ffn_norm_output[i].value / 256);
    }

    // 阶段4：FFN
    auto ffn_output = ffn_->Forward(ffn_input_int16);

    // 残差连接
    std::vector<int16_t> output(residual1.size());
    for (size_t i = 0; i < residual1.size(); ++i) {
        output[i] = residual1[i] + ffn_output[i];
    }

    return output;
}

} // namespace transformer
} // namespace dca
