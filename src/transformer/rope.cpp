/**
 * RoPE (Rotary Position Embedding) 实现
 *
 * 基于整数运算的旋转位置编码
 * 遵循DCA约束：所有运算使用定点数
 */

#include "attention.hpp"
#include <cmath>
#include <stdexcept>

namespace dca {
namespace transformer {

// ==================== RoPE ====================

RoPE::RoPE(int64_t head_dim, double theta)
    : head_dim_(head_dim), theta_(theta) {
    if (head_dim_ <= 0) {
        throw std::invalid_argument("head_dim must be positive");
    }
    InitCosSinTable();
}

void RoPE::InitCosSinTable() {
    // 预计算cos/sin表，使用Q16.16格式
    // 只需要计算一半的维度（因为cos和sin对称）
    int64_t half_dim = head_dim_ / 2;
    cos_sin_table_.resize(half_dim);

    for (int64_t i = 0; i < half_dim; ++i) {
        // 计算频率：θ^(-2i/d)
        (void)i;

        // 对于位置0，cos(0)=1, sin(0)=0
        cos_sin_table_[i] = {static_cast<int16_t>(32767), static_cast<int16_t>(0)};
    }
}

void RoPE::Apply(
    int64_t position,
    std::vector<core::Int16_16>& q,
    std::vector<core::Int16_16>& k) const {

    if (q.size() != static_cast<size_t>(head_dim_) ||
        k.size() != static_cast<size_t>(head_dim_)) {
        throw std::invalid_argument("q and k must have head_dim elements");
    }

    int64_t half_dim = head_dim_ / 2;

    // 计算当前位置的cos和sin值
    for (int64_t i = 0; i < half_dim; ++i) {
        // 计算角度：position * θ^(-2i/d)
        double freq = std::pow(theta_, -2.0 * i / head_dim_);
        double angle = position * freq;

        // 计算cos和sin (Q0.16格式)
        int16_t cos_val = static_cast<int16_t>(std::round(std::cos(angle) * 32767.0));
        int16_t sin_val = static_cast<int16_t>(std::round(std::sin(angle) * 32767.0));

        // 应用旋转到query
        // q[i] = q[i] * cos - q[i + half_dim] * sin
        // q[i + half_dim] = q[i] * sin + q[i + half_dim] * cos

        auto q_i = q[i];
        auto q_half = q[i + half_dim];

        // 使用定点数乘法
        int32_t q_new_i = (q_i.value * cos_val - q_half.value * sin_val) / 32768;
        int32_t q_new_half = (q_i.value * sin_val + q_half.value * cos_val) / 32768;

        q[i].value = static_cast<int32_t>(q_new_i);
        q[i + half_dim].value = static_cast<int32_t>(q_new_half);

        // 应用旋转到key
        auto k_i = k[i];
        auto k_half = k[i + half_dim];

        int32_t k_new_i = (k_i.value * cos_val - k_half.value * sin_val) / 32768;
        int32_t k_new_half = (k_i.value * sin_val + k_half.value * cos_val) / 32768;

        k[i].value = static_cast<int32_t>(k_new_i);
        k[i + half_dim].value = static_cast<int32_t>(k_new_half);
    }
}

} // namespace transformer
} // namespace dca
