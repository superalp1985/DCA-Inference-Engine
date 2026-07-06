#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace dca {
namespace transformer {

class KVCache {
public:
    struct Config {
        int64_t num_layers = 0;
        int64_t num_kv_heads = 0;
        int64_t head_dim = 0;
        int64_t max_seq_len = 0;
        bool use_quantization = false;
    };

private:
    Config config_;

    struct KVStorage {
        std::vector<std::vector<int8_t>> keys;
        std::vector<std::vector<int8_t>> values;
        int64_t current_len = 0;
    };

    std::vector<KVStorage> layer_kv_;

    struct QuantParams {
        int8_t key_scale = 0;
        int8_t value_scale = 0;
    };
    std::vector<QuantParams> quant_params_;

public:
    explicit KVCache(const Config& config);
    ~KVCache() = default;

    const std::vector<int8_t>& GetKeys(int layer_idx, int head_idx) const;
    const std::vector<int8_t>& GetValues(int layer_idx, int head_idx) const;

    void Update(
        int layer_idx,
        int head_idx,
        const std::vector<int8_t>& new_keys,
        const std::vector<int8_t>& new_values);

    int64_t GetSeqLen() const { return layer_kv_[0].current_len; }

    void Clear();
    size_t GetMemoryUsage() const;
};

} // namespace transformer
} // namespace dca
