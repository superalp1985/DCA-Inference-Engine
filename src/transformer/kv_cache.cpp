/**
 * KV Cache 实现
 *
 * 用于存储key和value的缓存，支持整数存储
 * 遵循DCA约束：所有数据使用整数格式
 */

#include "kv_cache.hpp"
#include <algorithm>
#include <stdexcept>
#include <cstring>

namespace dca {
namespace transformer {

// ==================== KVCache ====================

KVCache::KVCache(const Config& config)
    : config_(config) {

    if (config_.num_layers <= 0 ||
        config_.num_kv_heads <= 0 ||
        config_.head_dim <= 0 ||
        config_.max_seq_len <= 0) {
        throw std::invalid_argument("Invalid KVCache config");
    }

    // 分配存储空间
    layer_kv_.resize(config_.num_layers);

    for (int64_t layer = 0; layer < config_.num_layers; ++layer) {
        layer_kv_[layer].keys.resize(config_.num_kv_heads);
        layer_kv_[layer].values.resize(config_.num_kv_heads);

        for (int64_t head = 0; head < config_.num_kv_heads; ++head) {
            // 每个head分配 max_seq_len * head_dim 的空间
            size_t buffer_size = config_.max_seq_len * config_.head_dim;
            layer_kv_[layer].keys[head].resize(buffer_size, 0);
            layer_kv_[layer].values[head].resize(buffer_size, 0);
        }

        layer_kv_[layer].current_len = 0;
    }

    // 初始化量化参数
    if (config_.use_quantization) {
        quant_params_.resize(config_.num_layers);
        for (int64_t layer = 0; layer < config_.num_layers; ++layer) {
            quant_params_[layer].key_scale = 127;  // int8最大值
            quant_params_[layer].value_scale = 127;
        }
    }
}

const std::vector<int8_t>& KVCache::GetKeys(int layer_idx, int head_idx) const {
    if (layer_idx < 0 || layer_idx >= config_.num_layers) {
        throw std::out_of_range("Invalid layer index");
    }
    if (head_idx < 0 || head_idx >= config_.num_kv_heads) {
        throw std::out_of_range("Invalid head index");
    }

    return layer_kv_[layer_idx].keys[head_idx];
}

const std::vector<int8_t>& KVCache::GetValues(int layer_idx, int head_idx) const {
    if (layer_idx < 0 || layer_idx >= config_.num_layers) {
        throw std::out_of_range("Invalid layer index");
    }
    if (head_idx < 0 || head_idx >= config_.num_kv_heads) {
        throw std::out_of_range("Invalid head index");
    }

    return layer_kv_[layer_idx].values[head_idx];
}

void KVCache::Update(
    int layer_idx,
    int head_idx,
    const std::vector<int8_t>& new_keys,
    const std::vector<int8_t>& new_values) {

    if (layer_idx < 0 || layer_idx >= config_.num_layers) {
        throw std::out_of_range("Invalid layer index");
    }
    if (head_idx < 0 || head_idx >= config_.num_kv_heads) {
        throw std::out_of_range("Invalid head index");
    }

    auto& storage = layer_kv_[layer_idx];
    int64_t current_len = storage.current_len;
    const int64_t new_tokens =
        static_cast<int64_t>(new_keys.size() / static_cast<size_t>(config_.head_dim));

    // 检查容量
    if (current_len + new_tokens > config_.max_seq_len) {
        throw std::runtime_error("KV cache overflow");
    }

    // 检查数据大小
    if (new_keys.size() != new_values.size()) {
        throw std::invalid_argument("Keys and values must have same size");
    }

    // 复制新数据
    size_t offset = current_len * config_.head_dim;
    size_t copy_size = new_keys.size();

    if (offset + copy_size > storage.keys[head_idx].size()) {
        throw std::runtime_error("KV cache buffer overflow");
    }

    std::memcpy(&storage.keys[head_idx][offset], new_keys.data(), copy_size);
    std::memcpy(&storage.values[head_idx][offset], new_values.data(), copy_size);

    // 更新当前长度
    storage.current_len += new_tokens;
}

void KVCache::Clear() {
    for (auto& layer : layer_kv_) {
        for (int64_t head = 0; head < config_.num_kv_heads; ++head) {
            std::fill(layer.keys[head].begin(), layer.keys[head].end(), static_cast<int8_t>(0));
            std::fill(layer.values[head].begin(), layer.values[head].end(), static_cast<int8_t>(0));
        }
        layer.current_len = 0;
    }
}

size_t KVCache::GetMemoryUsage() const {
    size_t total = 0;

    for (const auto& layer : layer_kv_) {
        for (int64_t head = 0; head < config_.num_kv_heads; ++head) {
            total += layer.keys[head].size();
            total += layer.values[head].size();
        }
    }

    return total;  // 字节数
}

} // namespace transformer
} // namespace dca
