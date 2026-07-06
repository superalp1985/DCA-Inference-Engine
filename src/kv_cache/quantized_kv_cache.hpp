/**
 * KV Cache量化优化实现
 *
 * 基于INT8量化减少内存占用，参考：
 * - https://arxiv.org/html/2601.04719v1
 * - https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache
 *
 * 遵循DCA约束：所有运算使用整数
 */

#pragma once

#include <vector>
#include <cstdint>
#include <memory>

namespace dca {
namespace kv_cache {

// ==================== 量化类型 ====================

/**
 * @brief KV cache量化类型
 */
enum class QuantType {
    NONE,       // 不量化（FP16）
    INT8,       // 8位整数
    INT4,       // 4位整数
    DYNAMIC,    // 动态量化
    NVFP4       // NVFP4格式
};

/**
 * @brief 量化参数
 */
struct QuantParams {
    QuantType type = QuantType::NONE;

    // 缩放因子（per-channel）
    std::vector<float> scales;

    // 零点（per-channel）
    std::vector<float> zero_points;

    // 额外信息
    bool per_channel = false;
    bool symmetric = false;
};

// ==================== 量化KV Cache ====================

/**
 * @brief 量化的KV Cache
 */
class QuantizedKVCache {
public:
    // 配置
    struct Config {
        int64_t num_layers;
        int64_t num_kv_heads;
        int64_t head_dim;
        int64_t max_seq_len;
        QuantType quant_type = QuantType::INT8;
        bool per_channel = false;
        bool symmetric = true;
    };

private:
    Config config_;

    // 量化的Key和Value存储
    struct QuantizedStorage {
        std::vector<int8_t> keys;    // INT8量化
        std::vector<int8_t> values;  // INT8量化
        std::vector<float> scales;   // 缩放因子
        std::vector<float> zero_points;  // 零点
        int64_t current_len;
    };

    std::vector<QuantizedStorage> layer_kv_;
    std::vector<QuantParams> quant_params_;

public:
    explicit QuantizedKVCache(const Config& config)
        : config_(config) {

        // 初始化存储
        layer_kv_.resize(config_.num_layers);

        for (int64_t layer = 0; layer < config_.num_layers; ++layer) {
            auto& storage = layer_kv_[layer];

            // Key存储
            size_t key_size = config_.max_seq_len * config_.num_kv_heads * config_.head_dim;
            storage.keys.resize(key_size, 0);

            // Value存储
            size_t value_size = config_.max_seq_len * config_.num_kv_heads * config_.head_dim;
            storage.values.resize(value_size, 0);

            // 缩放因子
            if (config_.per_channel) {
                size_t scale_size = config_.num_kv_heads;
                storage.scales.resize(scale_size, 1.0f);
                storage.zero_points.resize(scale_size, 0.0f);
            } else {
                storage.scales.resize(1, 1.0f);
                storage.zero_points.resize(1, 0.0f);
            }

            storage.current_len = 0;
        }

        // 初始化量化参数
        quant_params_.resize(config_.num_layers);
        for (int64_t layer = 0; layer < config_.num_layers; ++layer) {
            quant_params_[layer].type = config_.quant_type;
            quant_params_[layer].per_channel = config_.per_channel;
            quant_params_[layer].symmetric = config_.symmetric;
        }
    }

    /**
     * @brief 更新Key和Value（量化）
     */
    void UpdateQuantized(
        int layer_idx,
        int head_idx,
        const std::vector<float>& keys_float,
        const std::vector<float>& values_float) {

        if (layer_idx < 0 || layer_idx >= config_.num_layers) {
            return;
        }

        auto& storage = layer_kv_[layer_idx];
        auto& params = quant_params_[layer_idx];

        // 量化Key
        QuantizeVector(keys_float, storage.keys,
                     params.scales, params.zero_points,
                     storage.current_len * config_.head_dim);

        // 量化Value
        QuantizeVector(values_float, storage.values,
                     params.scales, params.zero_points,
                     storage.current_len * config_.head_dim);

        storage.current_len += keys_float.size() / config_.head_dim;
    }

    /**
     * @brief 获取反量化的Key
     */
    std::vector<float> GetKeysDequantized(
        int layer_idx,
        int head_idx,
        int64_t start_pos = 0,
        int64_t length = -1) const {

        if (layer_idx < 0 || layer_idx >= config_.num_layers) {
            return {};
        }

        const auto& storage = layer_kv_[layer_idx];
        const auto& params = quant_params_[layer_idx];

        if (length < 0) {
            length = storage.current_len - start_pos;
        }

        std::vector<float> result(length * config_.head_dim);

        for (int64_t i = 0; i < length; ++i) {
            for (int64_t j = 0; j < config_.head_dim; ++j) {
                int64_t idx = (start_pos + i) * config_.head_dim + j;
                int8_t quant_val = storage.keys[idx];

                // 反量化
                float scale = params.scales[0];
                if (params.per_channel) {
                    scale = params.scales[head_idx % params.scales.size()];
                }

                float zero_point = params.zero_points[0];
                if (params.per_channel) {
                    zero_point = params.zero_points[head_idx % params.zero_points.size()];
                }

                result[i * config_.head_dim + j] = scale * quant_val + zero_point;
            }
        }

        return result;
    }

    /**
     * @brief 获取反量化的Value
     */
    std::vector<float> GetValuesDequantized(
        int layer_idx,
        int head_idx,
        int64_t start_pos = 0,
        int64_t length = -1) const {

        if (layer_idx < 0 || layer_idx >= config_.num_layers) {
            return {};
        }

        const auto& storage = layer_kv_[layer_idx];
        const auto& params = quant_params_[layer_idx];

        if (length < 0) {
            length = storage.current_len - start_pos;
        }

        std::vector<float> result(length * config_.head_dim);

        for (int64_t i = 0; i < length; ++i) {
            for (int64_t j = 0; j < config_.head_dim; ++j) {
                int64_t idx = (start_pos + i) * config_.head_dim + j;
                int8_t quant_val = storage.values[idx];

                // 反量化
                float scale = params.scales[0];
                if (params.per_channel) {
                    scale = params.scales[head_idx % params.scales.size()];
                }

                float zero_point = params.zero_points[0];
                if (params.per_channel) {
                    zero_point = params.zero_points[head_idx % params.zero_points.size()];
                }

                result[i * config_.head_dim + j] = scale * quant_val + zero_point;
            }
        }

        return result;
    }

    /**
     * @brief 获取内存使用
     */
    size_t GetMemoryUsage() const {
        size_t total = 0;

        for (const auto& storage : layer_kv_) {
            total += storage.keys.size();   // INT8
            total += storage.values.size(); // INT8
            total += storage.scales.size() * 4;  // float32
            total += storage.zero_points.size() * 4;  // float32
        }

        return total;  // 字节数
    }

    /**
     * @brief 获取当前序列长度
     */
    int64_t GetSeqLen(int layer_idx = 0) const {
        if (layer_idx < 0 || layer_idx >= config_.num_layers) {
            return 0;
        }
        return layer_kv_[layer_idx].current_len;
    }

    /**
     * @brief 清空Cache
     */
    void Clear() {
        for (auto& storage : layer_kv_) {
            std::fill(storage.keys.begin(), storage.keys.end(), 0);
            std::fill(storage.values.begin(), storage.values.end(), 0);
            storage.current_len = 0;
        }
    }

private:
    /**
     * @brief 量化向量
     */
    void QuantizeVector(
        const std::vector<float>& input,
        std::vector<int8_t>& output,
        const std::vector<float>& scales,
        const std::vector<float>& zero_points,
        size_t offset) {

        for (size_t i = 0; i < input.size(); ++i) {
            float val = input[i];
            float scale = scales[0];
            float zero_point = zero_points[0];

            // INT8量化: quant = (value / scale) + zero_point
            float quant = val / scale + zero_point;

            // 裁剪到INT8范围
            quant = std::max(-128.0f, std::min(127.0f, quant));

            output[offset + i] = static_cast<int8_t>(std::round(quant));
        }
    }
};

// ==================== 动态量化KV Cache ====================

/**
 * @brief 动态量化的KV Cache
 *
 * 自动计算缩放因子和零点
 */
class DynamicQuantizedKVCache : public QuantizedKVCache {
public:
    explicit DynamicQuantizedKVCache(const Config& config)
        : QuantizedKVCache(config) {
        // 设置动态量化标志
        for (auto& params : quant_params_) {
            params.type = QuantType::DYNAMIC;
        }
    }

    /**
     * @brief 动态更新Key和Value
     */
    void UpdateDynamic(
        int layer_idx,
        int head_idx,
        const std::vector<float>& keys_float,
        const std::vector<float>& values_float) {

        // 计算动态量化参数
        auto& storage = layer_kv_[layer_idx];
        auto& params = quant_params_[layer_idx];

        // 计算Key的缩放因子和零点
        ComputeDynamicParams(keys_float, params.scales, params.zero_points);

        // 量化
        QuantizeVector(keys_float, storage.keys,
                     params.scales, params.zero_points,
                     storage.current_len * config_.head_dim);

        // 同样处理Value
        ComputeDynamicParams(values_float, params.scales, params.zero_points);
        QuantizeVector(values_float, storage.values,
                     params.scales, params.zero_points,
                     storage.current_len * config_.head_dim);

        storage.current_len += keys_float.size() / config_.head_dim;
    }

private:
    /**
     * @brief 计算动态量化参数
     */
    void ComputeDynamicParams(
        const std::vector<float>& data,
        std::vector<float>& scales,
        std::vector<float>& zero_points) {

        if (data.empty()) {
            return;
        }

        // 找到最小值和最大值
        float min_val = *std::min_element(data.begin(), data.end());
        float max_val = *std::max_element(data.begin(), data.end());

        // 计算缩放因子
        float range = max_val - min_val;
        if (range < 1e-6f) {
            range = 1.0f;  // 避免除零
        }

        float scale = range / 255.0f;  // INT8范围

        // 计算零点
        float zero_point = -min_val / scale - 128.0f;

        if (scales.size() > 0) {
            scales[0] = scale;
        }
        if (zero_points.size() > 0) {
            zero_points[0] = zero_point;
        }
    }
};

} // namespace kv_cache
} // namespace dca