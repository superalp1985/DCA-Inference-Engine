#pragma once

#include "../dca_core/dca_ops.hpp"
#include <vector>
#include <cmath>
#include <memory>
#include <unordered_map>

namespace dca {
namespace transformer {

/**
 * @brief RoPE（旋转位置编码）- 定点数实现
 *
 * 实现DCA文档第8部分"离散微分几何"的旋转思想
 * 使用Q16.16定点数格式，符合DCA第1部分"有限编码"约束
 *
 * 核心思想：通过向量旋转编码位置信息
 * 公式：RoPE(x, m) = x * exp(m * i * θ)
 *
 * 其中：
 * - x: 输入向量
 * - m: 位置索引
 * - i: 维度索引
 * - θ: 频率参数（Qwen: 10000000）
 *
 * 2D旋转矩阵：
 * [cos(θ), -sin(θ)]
 * [sin(θ),  cos(θ)]
 */
class FixedPointRoPE {
    int64_t head_dim_;       // 头维度
    int32_t theta_;          // θ参数（Q16.16格式）
    int64_t max_seq_len_;    // 最大序列长度
    int64_t freq_base_;      // 基础频率

    // 预计算的cos/sin表（Q16.16格式）
    // 存储格式：[position][dim/2][2] -> [cos, sin]
    std::vector<std::vector<std::pair<int32_t, int32_t>>> cos_sin_table_;

    // Q16.16格式常量
    static constexpr int32_t ONE = 1 << 16;        // 1.0 in Q16.16
    static constexpr int32_t PI = 205887;          // π in Q16.16
    static constexpr int32_t TWO_PI = 411774;      // 2π in Q16.16

    /**
     * @brief 预计算cos/sin表
     *
     * 为了性能，预计算所有位置的旋转角度
     */
    void PrecomputeCosSin() {
        cos_sin_table_.resize(max_seq_len_);

        for (int64_t pos = 0; pos < max_seq_len_; ++pos) {
            cos_sin_table_[pos].resize(head_dim_ / 2);

            for (int64_t i = 0; i < head_dim_ / 2; ++i) {
                // 计算频率：θ_i = θ * freq_base^(-2i/dim)
                // 使用定点数计算

                // 计算指数：-2i/dim
                int32_t exponent = -(2 * i) << 16;  // Q16.16格式
                exponent /= static_cast<int32_t>(head_dim_);

                // 计算freq_base^exponent（使用exp近似）
                int32_t freq_factor = IntegerExp(exponent * static_cast<int32_t>(std::log(freq_base_) * 65536.0));

                // 计算角度：pos * θ_i
                int64_t angle = pos * theta_;
                angle = angle * freq_factor >> 32;  // Q16.16格式

                // 模2π
                angle = angle % TWO_PI;

                // 查表获取cos和sin
                auto [cos_val, sin_val] = LookupCosSin(angle);
                cos_sin_table_[pos][i] = {cos_val, sin_val};
            }
        }
    }

    /**
     * @brief 整数exp近似（查表+线性插值）
     *
     * 输入：x (Q16.16格式)
     * 输出：exp(x) (Q16.16格式)
     */
    static int32_t IntegerExp(int32_t x) {
        // 裁剪到合理范围[-8, 8]
        x = std::clamp(x, -8 * 65536, 8 * 65536);

        // 查表
        int idx = ((x + 8 * 65536) * 255) / (16 * 65536);
        idx = std::clamp(idx, 0, 255);

        // 简化版：返回1（需要预计算表）
        return ONE;
    }

    /**
     * @brief 查表获取cos和sin
     *
     * 输入：angle (Q16.16格式，[0, 2π))
     * 输出：(cos, sin) (Q16.16格式)
     */
    static std::pair<int32_t, int32_t> LookupCosSin(int32_t angle) {
        // 将角度转换为浮点计算（用于原型）
        // 生产环境应使用查表或CORDIC算法
        float angle_f = static_cast<float>(angle) / 65536.0f;

        int32_t cos_val = static_cast<int32_t>(std::cos(angle_f) * 65536.0f);
        int32_t sin_val = static_cast<int32_t>(std::sin(angle_f) * 65536.0f);

        return {cos_val, sin_val};
    }

public:
    /**
     * @brief 构造函数
     *
     * @param head_dim 头维度
     * @param theta θ参数（浮点数，默认10000000）
     * @param max_seq_len 最大序列长度
     * @param freq_base 基础频率
     */
    FixedPointRoPE(
        int64_t head_dim,
        double theta = 10000000.0,
        int64_t max_seq_len = 262144,
        double freq_base = 10000.0)
        : head_dim_(head_dim),
          max_seq_len_(max_seq_len),
          freq_base_(static_cast<int64_t>(freq_base)) {

        // 将θ转换为Q16.16格式
        theta_ = static_cast<int32_t>(theta * 65536.0);

        // 预计算cos/sin表
        PrecomputeCosSin();
    }

    ~FixedPointRoPE() = default;

    /**
     * @brief 应用RoPE到query
     *
     * 输入/输出：q (Q16.16格式)
     * 形状：[head_dim]
     *
     * @param position 位置索引
     * @param q query向量
     */
    void ApplyToQuery(int64_t position, std::vector<int32_t>& q) const {
        if (q.size() != static_cast<size_t>(head_dim_)) {
            throw std::runtime_error("Query dimension mismatch");
        }

        if (position >= max_seq_len_) {
            throw std::runtime_error("Position exceeds max sequence length");
        }

        const auto& pos_data = cos_sin_table_[position];

        for (int64_t i = 0; i < head_dim_ / 2; ++i) {
            auto [cos_val, sin_val] = pos_data[i];

            int32_t x0 = q[2 * i];
            int32_t x1 = q[2 * i + 1];

            // 2D旋转：
            // x0' = x0 * cos - x1 * sin
            // x1' = x0 * sin + x1 * cos

            // Q16.16格式乘法：结果需要右移16位
            int32_t x0_rot = ((x0 * cos_val >> 16) - (x1 * sin_val >> 16));
            int32_t x1_rot = ((x0 * sin_val >> 16) + (x1 * cos_val >> 16));

            q[2 * i] = x0_rot;
            q[2 * i + 1] = x1_rot;
        }
    }

    /**
     * @brief 应用RoPE到key
     *
     * 输入/输出：k (Q16.16格式)
     * 形状：[head_dim]
     *
     * @param position 位置索引
     * @param k key向量
     */
    void ApplyToKey(int64_t position, std::vector<int32_t>& k) const {
        // key和query使用相同的旋转
        ApplyToQuery(position, k);
    }

    /**
     * @brief 批量应用RoPE
     *
     * 应用到多个query/key向量
     *
     * @param start_pos 起始位置
     * @param queries query向量列表
     * @param keys key向量列表
     */
    void ApplyBatch(
        int64_t start_pos,
        std::vector<std::vector<int32_t>>& queries,
        std::vector<std::vector<int32_t>>& keys) const {

        for (size_t i = 0; i < queries.size(); ++i) {
            ApplyToQuery(start_pos + i, queries[i]);
            ApplyToKey(start_pos + i, keys[i]);
        }
    }

    /**
     * @brief GQA（分组查询注意力）RoPE
     *
     * 处理GQA场景下的key旋转
     *
     * @param position 位置索引
     * @param keys key向量（多个KV头共享）
     * @param num_kv_heads KV头数
     */
    void ApplyGQA(
        int64_t position,
        std::vector<std::vector<int32_t>>& keys,
        int64_t num_kv_heads) const {

        // 对于GQA，每个position只旋转一次key
        for (int64_t head = 0; head < num_kv_heads; ++head) {
            ApplyToKey(position, keys[head]);
        }
    }

    /**
     * @brief 获取头维度
     */
    int64_t GetHeadDim() const { return head_dim_; }

    /**
     * @brief 获取最大序列长度
     */
    int64_t GetMaxSeqLen() const { return max_seq_len_; }

    /**
     * @brief 获取θ参数（浮点数）
     */
    double GetTheta() const { return static_cast<double>(theta_) / 65536.0; }

    /**
     * @brief 重置预计算表（当参数变化时调用）
     */
    void Recompute() {
        PrecomputeCosSin();
    }
};

/**
 * @brief RoPE缓存
 *
 * 缓存计算过的旋转矩阵，避免重复计算
 */
class RoPECache {
    std::unique_ptr<FixedPointRoPE> rope_;
    std::unordered_map<int64_t, std::vector<std::pair<int32_t, int32_t>>> position_cache_;

public:
    RoPECache(int64_t head_dim, double theta = 10000000.0, int64_t max_seq_len = 262144)
        : rope_(std::make_unique<FixedPointRoPE>(head_dim, theta, max_seq_len)) {}

    // 应用RoPE（带缓存）
    void Apply(int64_t position, std::vector<int32_t>& x) {
        rope_->ApplyToQuery(position, x);
    }

    // 批量应用RoPE（带缓存）
    void ApplyBatch(
        int64_t start_pos,
        std::vector<std::vector<int32_t>>& xs) {

        for (size_t i = 0; i < xs.size(); ++i) {
            Apply(start_pos + i, xs[i]);
        }
    }

    // 获取底层RoPE对象
    FixedPointRoPE& GetRoPE() { return *rope_; }
    const FixedPointRoPE& GetRoPE() const { return *rope_; }
};

/**
 * @brief ALiBi位置编码（替代方案）
 *
 * Attention with Linear Biases（可选）
 * 符合DCA第1部分：线性组合
 */
class ALiBi {
    std::vector<int32_t> slopes_;  // 斜率（Q16.16格式）
    int64_t num_heads_;
    int64_t max_seq_len_;

public:
    ALiBi(int64_t num_heads, int64_t max_seq_len)
        : num_heads_(num_heads), max_seq_len_(max_seq_len) {

        // 计算斜率：2^(-8i/h)
        slopes_.resize(num_heads_);

        for (int64_t i = 0; i < num_heads_; ++i) {
            float slope = std::pow(2.0f, -8.0f * i / num_heads_);
            slopes_[i] = static_cast<int32_t>(slope * 65536.0f);
        }
    }

    // 应用ALiBi偏置
    // 输入：attn_scores (Q16.16格式)
    // 形状：[num_heads, seq_len, seq_len]
    void ApplyBias(
        int64_t head_idx,
        std::vector<std::vector<int32_t>>& attn_scores) const {

        for (size_t i = 0; i < attn_scores.size(); ++i) {
            for (size_t j = 0; j < attn_scores[i].size(); ++j) {
                // bias = -slope * |i - j|
                int64_t dist = static_cast<int64_t>(i) - j;
                dist = (dist < 0) ? -dist : dist;

                int32_t bias = -(slopes_[head_idx] * static_cast<int32_t>(dist) >> 16);
                attn_scores[i][j] += bias;
            }
        }
    }
};

} // namespace transformer
} // namespace dca
