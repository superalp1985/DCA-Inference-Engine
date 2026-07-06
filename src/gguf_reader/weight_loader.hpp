#pragma once

#include "gguf.hpp"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace dca {
namespace gguf {

enum class WeightType {
    UNKNOWN,
    TOKEN_EMBEDDING,
    OUTPUT,
    ATTENTION_QKV,
    ATTENTION_OUTPUT,
    ATTENTION_GATE,
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
    ATTENTION_NORM,
    POST_ATTENTION_NORM,
    OUTPUT_NORM,
    SSM,
};

struct WeightInfo {
    std::string name;
    WeightType type = WeightType::UNKNOWN;
    int64_t layer_idx = -1;
    std::vector<uint64_t> dimensions;
    GGMLType dtype = GGMLType::F32;
    uint64_t offset = 0;
    size_t size = 0;
    QuantizationInfo quantization;
};

struct LoadedWeight {
    WeightInfo info;
    std::vector<uint8_t> data;
    std::vector<int8_t> dequantized_i8;
};

class WeightLoader {
public:
    struct Config {
        bool lazy_load = true;
        bool cache_dequantized = false;
        bool use_mmap = false;
    };

    struct Stats {
        int64_t total_weights = 0;
        int64_t loaded_weights = 0;
        int64_t dequantized_weights = 0;
        double total_load_time = 0.0;
        double total_dequant_time = 0.0;
    };

private:
    Config config_;
    Stats stats_;
    std::unique_ptr<GGUFReader> reader_;
    std::unordered_map<std::string, std::shared_ptr<LoadedWeight>> loaded_weights_;
    std::unordered_map<std::string, WeightInfo> weight_infos_;
    QwenConfig model_config_;

public:
    explicit WeightLoader(const Config& config = Config{});

    bool Open(const std::string& path);
    void Close();

    const QwenConfig& GetModelConfig() const { return model_config_; }
    const std::unordered_map<std::string, WeightInfo>& GetWeightInfos() const {
        return weight_infos_;
    }

    bool HasWeight(const std::string& name) const;
    const WeightInfo& GetWeightInfo(const std::string& name) const;
    std::shared_ptr<LoadedWeight> LoadWeight(const std::string& name,
                                             bool dequantize = false);
std::vector<std::shared_ptr<LoadedWeight>> LoadWeights(
        const std::vector<std::string>& names,
        bool dequantize = false);

    const Stats& GetStats() const { return stats_; }
    void ResetStats() { stats_ = Stats{}; }

private:
    void ScanWeights();
    WeightInfo ParseWeightName(const GGUFTensorInfo& tensor) const;
    std::vector<int8_t> DequantizeWeight(
        const std::vector<uint8_t>& data,
        const WeightInfo& info) const;
};

std::vector<int64_t> MatVecKQuantInt8Q16(
    const LoadedWeight& weight,
    const std::vector<int8_t>& input,
    size_t max_outputs = 0);

struct QuantizedActivation {
    std::vector<int8_t> values;
    uint8_t right_shift = 0;
    uint8_t source_fraction_bits = 8;
    bool saturated = false;
};

QuantizedActivation QuantizeQ8_8ToInt8(const std::vector<int16_t>& input);

std::vector<int32_t> WeightToQ16(const LoadedWeight& weight);
std::vector<int32_t> DecodeKQuantRowQ16(const LoadedWeight& weight, size_t row_index);

std::vector<int64_t> ProjectKQuantQ8_8ToQ16(
    const LoadedWeight& weight,
    const std::vector<int16_t>& input_q8_8,
    size_t max_outputs = 0);

class QwenWeightLoader {
    std::unique_ptr<WeightLoader> loader_;

public:
    explicit QwenWeightLoader(const std::string& model_path);

    bool LoadAllMetadataOnly();
    const QwenConfig& GetModelConfig() const { return loader_->GetModelConfig(); }
    const std::unordered_map<std::string, WeightInfo>& GetWeightInfos() const {
        return loader_->GetWeightInfos();
    }
    std::shared_ptr<LoadedWeight> LoadWeight(const std::string& name, bool dequantize = false);

    std::shared_ptr<LoadedWeight> GetTokenEmbedding(bool dequantize = false);
    std::shared_ptr<LoadedWeight> GetOutputLayer(bool dequantize = false);
    std::shared_ptr<LoadedWeight> GetAttentionQKV(int64_t layer_idx, bool dequantize = false);
    std::shared_ptr<LoadedWeight> GetAttentionOutput(int64_t layer_idx, bool dequantize = false);

    struct FFNWeights {
        std::shared_ptr<LoadedWeight> gate;
        std::shared_ptr<LoadedWeight> up;
        std::shared_ptr<LoadedWeight> down;
    };
    FFNWeights GetFFNWeights(int64_t layer_idx, bool dequantize = false);

    struct NormWeights {
        std::shared_ptr<LoadedWeight> attn_norm;
        std::shared_ptr<LoadedWeight> post_attention_norm;
    };
    NormWeights GetNormWeights(int64_t layer_idx, bool dequantize = false);

    struct LayerWeights {
        std::shared_ptr<LoadedWeight> attention_qkv;
        std::shared_ptr<LoadedWeight> attention_output;
        FFNWeights ffn;
        NormWeights norm;
    };
    LayerWeights GetLayerWeights(int64_t layer_idx, bool dequantize = false);

    const WeightLoader::Stats& GetStats() const { return loader_->GetStats(); }

private:
    std::shared_ptr<LoadedWeight> GetWeight(const std::string& name, bool dequantize);
};

} // namespace gguf
} // namespace dca
