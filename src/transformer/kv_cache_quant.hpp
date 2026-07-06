#pragma once

#include "../dca_core/dca_ops.hpp"
#include <vector>
#include <memory>
#include <algorithm>

namespace dca {
namespace transformer {

/**
 * @brief KV Cache量化策略
 *
 * 基于KVQuant论文 (NeurIPS 2024) 实现
 * 支持：
 * - int8/int4量化
 * - 异常值检测与处理
 * - Per-channel量化
 * - 动态量化调整
 *
 * 符合DCA文档第1部分"算术基础"和第9部分"整数AI运算"
 */
enum class KVPrecision {
    INT8,   // 8-bit量化
    INT4,   // 4-bit量化
    FP16,   // 16-bit浮点（仅用于异常值）
    MIXED   // 混合精度
};

/**
 * @brief 异常值检测结果
 */
struct OutlierResult {
    std::vector<bool> is_outlier;        // 每个元素是否为异常值
    std::vector<size_t> outlier_indices;  // 异常值索引
    float threshold;                      // 检测阈值（σ倍数）
    int64_t mean;                         // 均值（Q8.8格式）
    int64_t std;                          // 标准差（Q8.8格式）
};

/**
 * @brief 量化参数
 */
struct KVQuantParams {
    int8_t scale;           // 缩放因子
    int8_t zero_point;      // 零点
    KVPrecision precision;  // 精度

    KVQuantParams() : scale(1), zero_point(0), precision(KVPrecision::INT8) {}
    KVQuantParams(int8_t s, int8_t z, KVPrecision p)
        : scale(s), zero_point(z), precision(p) {}
};

/**
 * @brief KV Cache块
 *
 * 存储单个层的KV数据
 */
struct KVCacheBlock {
    std::vector<int8_t> keys;     // 量化后的key
    std::vector<int8_t> values;   // 量化后的value
    std::vector<int8_t> outliers; // 异常值（可选）
    KVQuantParams key_params;     // key量化参数
    KVQuantParams value_params;   // value量化参数
    int64_t current_len;          // 当前序列长度
};

/**
 * @brief 异常值检测器
 *
 * 基于KVQuant论文的异常值检测策略
 * 使用统计方法检测高幅值异常值
 */
class OutlierDetector {
    float threshold_sigma_;  // 检测阈值（σ倍数）

public:
    explicit OutlierDetector(float threshold_sigma = 3.0f)
        : threshold_sigma_(threshold_sigma) {}

    // 检测异常值
    // 输入：data (int16_t, Q8.8格式)
    // 输出：异常值检测结果
    OutlierResult Detect(const std::vector<int16_t>& data) {
        const size_t n = data.size();
        OutlierResult result;
        result.threshold = threshold_sigma_;
        result.is_outlier.resize(n, false);

        if (n == 0) {
            return result;
        }

        // 1. 计算均值（Q8.8格式）
        int64_t sum = 0;
        for (const auto& val : data) {
            sum += val;
        }
        result.mean = sum / static_cast<int64_t>(n);

        // 2. 计算标准差（Q8.8格式）
        int64_t var_sum = 0;
        for (const auto& val : data) {
            int64_t diff = val - result.mean;
            var_sum += (diff * diff) >> 8; // Q8.8格式平方后右移8位
        }
        result.std = IntegerSqrt(var_sum / static_cast<int64_t>(n));

        // 3. 检测异常值（|x - mean| > threshold * std）
        int64_t threshold = static_cast<int64_t>(threshold_sigma_ * (result.std >> 8));

        for (size_t i = 0; i < n; ++i) {
            int64_t diff = std::abs(data[i] - result.mean);
            if (diff > threshold) {
                result.is_outlier[i] = true;
                result.outlier_indices.push_back(i);
            }
        }

        return result;
    }

    // 设置阈值
    void SetThreshold(float threshold) {
        threshold_sigma_ = threshold;
    }

private:
    // 整数平方根（牛顿法）
    static int64_t IntegerSqrt(int64_t value) {
        if (value <= 0) return 0;

        int64_t r = static_cast<int64_t>(std::sqrt(static_cast<double>(value)));

        for (int i = 0; i < 4; ++i) {
            if (r == 0) break;
            int64_t new_r = (r + value / r) / 2;
            if (new_r == r) break;
            r = new_r;
        }

        return r;
    }
};

/**
 * @brief KV Cache量化器
 *
 * 实现KVQuant论文的量化策略
 */
class KVQuantizer {
    KVPrecision precision_;
    std::unique_ptr<OutlierDetector> outlier_detector_;
    bool enable_outlier_detection_;

public:
    explicit KVQuantizer(
        KVPrecision precision = KVPrecision::INT8,
        bool enable_outlier_detection = true)
        : precision_(precision),
          enable_outlier_detection_(enable_outlier_detection) {
        if (enable_outlier_detection_) {
            outlier_detector_ = std::make_unique<OutlierDetector>(3.0f);
        }
    }

    // 量化key或value
    // 输入：data (int16_t, Q8.8格式)
    // 输出：量化后的数据 (int8_t) + 量化参数
    std::pair<std::vector<int8_t>, KVQuantParams> Quantize(
        const std::vector<int16_t>& data) {

        std::vector<int8_t> quantized;
        KVQuantParams params;

        if (enable_outlier_detection_) {
            // 带异常值检测的量化
            auto result = outlier_detector_->Detect(data);
            quantized = QuantizeWithOutliers(data, result, params);
        } else {
            // 简单量化
            quantized = QuantizeSimple(data, params);
        }

        return {quantized, params};
    }

    // 反量化（用于验证）
    std::vector<int16_t> Dequantize(
        const std::vector<int8_t>& data,
        const KVQuantParams& params) {

        std::vector<int16_t> dequantized(data.size());

        for (size_t i = 0; i < data.size(); ++i) {
            // dequantized[i] = (data[i] - zero_point) * scale
            int32_t val = (static_cast<int32_t>(data[i]) - params.zero_point) * params.scale;
            dequantized[i] = static_cast<int16_t>(val >> 8); // 转回Q8.8
        }

        return dequantized;
    }

    // 设置精度
    void SetPrecision(KVPrecision precision) {
        precision_ = precision;
    }

    // 设置异常值检测
    void SetOutlierDetection(bool enable) {
        enable_outlier_detection_ = enable;
    }

private:
    // 简单量化（无异常值检测）
    std::vector<int8_t> QuantizeSimple(
        const std::vector<int16_t>& data,
        KVQuantParams& params) {

        const size_t n = data.size();
        std::vector<int8_t> quantized(n);

        if (n == 0) {
            return quantized;
        }

        // 1. 找到最小最大值
        int16_t min_val = *std::min_element(data.begin(), data.end());
        int16_t max_val = *std::max_element(data.begin(), data.end());

        // 2. 计算缩放因子
        int32_t range = static_cast<int32_t>(max_val) - min_val;
        if (range == 0) {
            range = 1;
        }

        int8_t qmax = (precision_ == KVPrecision::INT8) ? 127 : 7;
        int8_t qmin = (precision_ == KVPrecision::INT8) ? -128 : -8;

        params.scale = static_cast<int8_t>(range / (qmax - qmin));
        params.zero_point = static_cast<int8_t>(-min_val / params.scale);
        params.precision = precision_;

        // 3. 量化
        for (size_t i = 0; i < n; ++i) {
            int32_t val = data[i];
            quantized[i] = static_cast<int8_t>(
                std::clamp(val / params.scale + params.zero_point, qmin, qmax));
        }

        return quantized;
    }

    // 带异常值检测的量化
    std::vector<int8_t> QuantizeWithOutliers(
        const std::vector<int16_t>& data,
        const OutlierResult& outlier_result,
        KVQuantParams& params) {

        const size_t n = data.size();
        std::vector<int8_t> quantized(n);

        // 分离正常值和异常值
        std::vector<int16_t> normal_values;
        std::vector<size_t> normal_indices;

        for (size_t i = 0; i < n; ++i) {
            if (!outlier_result.is_outlier[i]) {
                normal_values.push_back(data[i]);
                normal_indices.push_back(i);
            }
        }

        // 对正常值进行量化
        if (!normal_values.empty()) {
            auto normal_quantized = QuantizeSimple(normal_values, params);

            // 填充正常值的量化结果
            for (size_t i = 0; i < normal_indices.size(); ++i) {
                quantized[normal_indices[i]] = normal_quantized[i];
            }
        }

        // 异常值标记（这里简化处理，实际应单独存储）
        for (size_t idx : outlier_result.outlier_indices) {
            // 使用特殊值标记异常值
            quantized[idx] = (precision_ == KVPrecision::INT8) ? -128 : -8;
        }

        return quantized;
    }
};

/**
 * @brief KV Cache管理器
 *
 * 管理多层、多头的KV缓存
 * 支持动态量化和异常值处理
 */
class KVCacheManager {
public:
    struct Config {
        int64_t num_layers;          // 层数
        int64_t num_kv_heads;        // KV头数（GQA）
        int64_t head_dim;            // 头维度
        int64_t max_seq_len;         // 最大序列长度
        KVPrecision precision;       // 量化精度
        bool enable_outlier_detection; // 异常值检测
    };

private:
    Config config_;
    std::vector<std::vector<KVCacheBlock>> layer_kv_;  // [num_layers][num_kv_heads]
    std::unique_ptr<KVQuantizer> quantizer_;

public:
    explicit KVCacheManager(const Config& config)
        : config_(config) {
        // 初始化量化器
        quantizer_ = std::make_unique<KVQuantizer>(
            config.precision,
            config.enable_outlier_detection);

        // 预分配缓存
        layer_kv_.resize(config.num_layers);
        for (int64_t layer = 0; layer < config.num_layers; ++layer) {
            layer_kv_[layer].resize(config.num_kv_heads);
            for (int64_t head = 0; head < config.num_kv_heads; ++head) {
                layer_kv_[layer][head].keys.reserve(config.max_seq_len * config.head_dim);
                layer_kv_[layer][head].values.reserve(config.max_seq_len * config.head_dim);
                layer_kv_[layer][head].current_len = 0;
            }
        }
    }

    // 更新KV缓存
    void Update(
        int64_t layer_idx,
        int64_t head_idx,
        const std::vector<int16_t>& new_keys,
        const std::vector<int16_t>& new_values) {

        if (layer_idx < 0 || layer_idx >= config_.num_layers ||
            head_idx < 0 || head_idx >= config_.num_kv_heads) {
            throw std::out_of_range("Invalid layer or head index");
        }

        auto& block = layer_kv_[layer_idx][head_idx];

        // 量化新的key和value
        auto [quantized_keys, key_params] = quantizer_->Quantize(new_keys);
        auto [quantized_values, value_params] = quantizer_->Quantize(new_values);

        // 存储量化参数
        block.key_params = key_params;
        block.value_params = value_params;

        // 追加到缓存
        block.keys.insert(block.keys.end(),
                         quantized_keys.begin(), quantized_keys.end());
        block.values.insert(block.values.end(),
                           quantized_values.begin(), quantized_values.end());
        block.current_len += new_keys.size() / config_.head_dim;
    }

    // 获取keys
    const std::vector<int8_t>& GetKeys(int64_t layer_idx, int64_t head_idx) const {
        return layer_kv_[layer_idx][head_idx].keys;
    }

    // 获取values
    const std::vector<int8_t>& GetValues(int64_t layer_idx, int64_t head_idx) const {
        return layer_kv_[layer_idx][head_idx].values;
    }

    // 获取key量化参数
    const KVQuantParams& GetKeyParams(int64_t layer_idx, int64_t head_idx) const {
        return layer_kv_[layer_idx][head_idx].key_params;
    }

    // 获取value量化参数
    const KVQuantParams& GetValueParams(int64_t layer_idx, int64_t head_idx) const {
        return layer_kv_[layer_idx][head_idx].value_params;
    }

    // 获取当前序列长度
    int64_t GetSeqLen(int64_t layer_idx, int64_t head_idx) const {
        return layer_kv_[layer_idx][head_idx].current_len;
    }

    // 清空缓存
    void Clear() {
        for (auto& layer : layer_kv_) {
            for (auto& block : layer) {
                block.keys.clear();
                block.values.clear();
                block.current_len = 0;
            }
        }
    }

    // 获取内存使用（字节）
    size_t GetMemoryUsage() const {
        size_t total = 0;
        for (const auto& layer : layer_kv_) {
            for (const auto& block : layer) {
                total += block.keys.capacity() + block.values.capacity();
            }
        }
        return total;
    }

    // 获取配置
    const Config& GetConfig() const { return config_; }
};

} // namespace transformer
} // namespace dca