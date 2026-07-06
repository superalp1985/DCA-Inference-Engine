#include "weight_loader.hpp"
#include "k_quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace dca {
namespace gguf {

namespace {

int64_t RoundShiftSigned(int64_t value, uint8_t shift) {
    if (shift == 0) return value;
    const int64_t bias = int64_t{1} << (shift - 1);
    if (value >= 0) return (value + bias) >> shift;
    return -(((-value) + bias) >> shift);
}

int8_t ClampSymmetricI8(int64_t value, bool* saturated = nullptr) {
    if (value > 127) {
        if (saturated) *saturated = true;
        return 127;
    }
    if (value < -127) {
        if (saturated) *saturated = true;
        return -127;
    }
    return static_cast<int8_t>(value);
}

} // namespace

WeightLoader::WeightLoader(const Config& config) : config_(config) {}

bool WeightLoader::Open(const std::string& path) {
    const auto start = std::chrono::high_resolution_clock::now();
    try {
        reader_ = std::make_unique<GGUFReader>(path);
        if (!reader_->Open()) return false;
        if (!reader_->ReadHeader()) return false;
        if (!reader_->ReadMetadata()) return false;
        if (!reader_->ReadTensorInfos()) return false;

        model_config_ = reader_->GetQwenConfig();
        ScanWeights();

        const auto end = std::chrono::high_resolution_clock::now();
        stats_.total_load_time += std::chrono::duration<double>(end - start).count();
        return true;
    } catch (...) {
        return false;
    }
}

void WeightLoader::Close() {
    reader_.reset();
    loaded_weights_.clear();
    weight_infos_.clear();
    model_config_ = QwenConfig{};
}

void WeightLoader::ScanWeights() {
    weight_infos_.clear();
    for (const auto& kv : reader_->GetTensorInfos()) {
        WeightInfo info = ParseWeightName(kv.second);
        weight_infos_.emplace(info.name, std::move(info));
    }
    stats_.total_weights = static_cast<int64_t>(weight_infos_.size());
}

WeightInfo WeightLoader::ParseWeightName(const GGUFTensorInfo& tensor) const {
    WeightInfo info;
    info.name = tensor.name;
    info.dimensions = tensor.dimensions;
    info.dtype = tensor.dtype;
    info.offset = tensor.offset;
    info.size = tensor.GetByteSize();
    info.quantization = QuantizationInfo::FromDtype(tensor.dtype);

    const std::string& name = tensor.name;
    if (name == "token_embd.weight") {
        info.type = WeightType::TOKEN_EMBEDDING;
    } else if (name == "output.weight") {
        info.type = WeightType::OUTPUT;
    } else if (name == "output_norm.weight") {
        info.type = WeightType::OUTPUT_NORM;
    } else if (name.rfind("blk.", 0) == 0) {
        const size_t first_dot = name.find('.');
        const size_t second_dot = name.find('.', first_dot + 1);
        if (second_dot != std::string::npos) {
            info.layer_idx = std::stoll(name.substr(first_dot + 1, second_dot - first_dot - 1));
        }

        if (name.find(".attn_qkv.weight") != std::string::npos) {
            info.type = WeightType::ATTENTION_QKV;
        } else if (name.find(".attn_output.weight") != std::string::npos ||
                   name.find(".attn_o.weight") != std::string::npos) {
            info.type = WeightType::ATTENTION_OUTPUT;
        } else if (name.find(".attn_gate.weight") != std::string::npos) {
            info.type = WeightType::ATTENTION_GATE;
        } else if (name.find(".ffn_gate.weight") != std::string::npos) {
            info.type = WeightType::FFN_GATE;
        } else if (name.find(".ffn_up.weight") != std::string::npos) {
            info.type = WeightType::FFN_UP;
        } else if (name.find(".ffn_down.weight") != std::string::npos) {
            info.type = WeightType::FFN_DOWN;
        } else if (name.find(".attn_norm.weight") != std::string::npos) {
            info.type = WeightType::ATTENTION_NORM;
        } else if (name.find(".post_attention_norm.weight") != std::string::npos ||
                   name.find(".ffn_norm.weight") != std::string::npos) {
            info.type = WeightType::POST_ATTENTION_NORM;
        } else if (name.find(".ssm_") != std::string::npos) {
            info.type = WeightType::SSM;
        }
    }

    return info;
}

bool WeightLoader::HasWeight(const std::string& name) const {
    return weight_infos_.find(name) != weight_infos_.end();
}

const WeightInfo& WeightLoader::GetWeightInfo(const std::string& name) const {
    auto it = weight_infos_.find(name);
    if (it == weight_infos_.end()) throw std::runtime_error("Weight not found: " + name);
    return it->second;
}

std::shared_ptr<LoadedWeight> WeightLoader::LoadWeight(
    const std::string& name,
    bool dequantize) {
    auto cached = loaded_weights_.find(name);
    if (cached != loaded_weights_.end()) {
        if (dequantize && cached->second->dequantized_i8.empty()) {
            cached->second->dequantized_i8 =
                DequantizeWeight(cached->second->data, cached->second->info);
            ++stats_.dequantized_weights;
        }
        return cached->second;
    }

    const auto start = std::chrono::high_resolution_clock::now();
    auto loaded = std::make_shared<LoadedWeight>();
    loaded->info = GetWeightInfo(name);
    loaded->data = reader_->LoadTensor(name);

    if (dequantize || config_.cache_dequantized) {
        const auto dq_start = std::chrono::high_resolution_clock::now();
        loaded->dequantized_i8 = DequantizeWeight(loaded->data, loaded->info);
        const auto dq_end = std::chrono::high_resolution_clock::now();
        stats_.total_dequant_time += std::chrono::duration<double>(dq_end - dq_start).count();
        ++stats_.dequantized_weights;
    }

    loaded_weights_.emplace(name, loaded);
    ++stats_.loaded_weights;
    const auto end = std::chrono::high_resolution_clock::now();
    stats_.total_load_time += std::chrono::duration<double>(end - start).count();
    return loaded;
}

std::vector<std::shared_ptr<LoadedWeight>> WeightLoader::LoadWeights(
    const std::vector<std::string>& names,
    bool dequantize) {
    std::vector<std::shared_ptr<LoadedWeight>> out;
    out.reserve(names.size());
    for (const auto& name : names) out.push_back(LoadWeight(name, dequantize));
    return out;
}

std::vector<int8_t> WeightLoader::DequantizeWeight(
    const std::vector<uint8_t>& data,
    const WeightInfo& info) const {
    TensorDataReader reader(
        GGUFTensorInfo{info.name,
                       static_cast<uint32_t>(info.dimensions.size()),
                       info.dimensions,
                       info.dtype,
                       info.offset},
        data);

    switch (info.dtype) {
        case GGMLType::Q4_K:
            return reader.ReadQ4_K();
        case GGMLType::Q5_K:
            return reader.ReadQ5_K();
        case GGMLType::Q6_K:
            return reader.ReadQ6_K();
        case GGMLType::Q8_0:
            return reader.ReadQ8_0();
        case GGMLType::I8:
            return std::vector<int8_t>(data.begin(), data.end());
        case GGMLType::F16: {
            auto floats = reader.ReadF16();
            std::vector<int8_t> out(floats.size(), 0);
            for (size_t i = 0; i < floats.size(); ++i) {
                out[i] = static_cast<int8_t>(std::clamp<int32_t>(
                    static_cast<int32_t>(std::round(floats[i])), -128, 127));
            }
            return out;
        }
        case GGMLType::F32: {
            auto floats = reader.ReadF32();
            std::vector<int8_t> out(floats.size(), 0);
            for (size_t i = 0; i < floats.size(); ++i) {
                out[i] = static_cast<int8_t>(std::clamp<int32_t>(
                    static_cast<int32_t>(std::round(floats[i])), -128, 127));
            }
            return out;
        }
        default: {
            throw std::runtime_error(
                "Dequantization not implemented for tensor " + info.name +
                " (dtype " + std::to_string(static_cast<int>(info.dtype)) + ")");
        }
    }
}

std::vector<int64_t> MatVecKQuantInt8Q16(
    const LoadedWeight& weight,
    const std::vector<int8_t>& input,
    size_t max_outputs) {
    if (weight.info.dimensions.size() < 2) {
        throw std::invalid_argument("K-quant matvec requires a rank-2 tensor: " +
                                    weight.info.name);
    }

    const size_t input_size = static_cast<size_t>(weight.info.dimensions[0]);
    const size_t output_size = static_cast<size_t>(weight.info.dimensions[1]);
    if (input.size() != input_size) {
        throw std::invalid_argument("K-quant matvec input size mismatch for: " +
                                    weight.info.name);
    }

    size_t block_bytes = 0;
    int64_t (*dot_fn)(const uint8_t*, const int8_t*, size_t, size_t) = nullptr;
    switch (weight.info.dtype) {
        case GGMLType::Q4_K:
            block_bytes = kquant::Q4_K_BLOCK_SIZE;
            dot_fn = kquant::DotQ4KInt8Q16;
            break;
        case GGMLType::Q5_K:
            block_bytes = kquant::Q5_K_BLOCK_SIZE;
            dot_fn = kquant::DotQ5KInt8Q16;
            break;
        case GGMLType::Q6_K:
            block_bytes = kquant::Q6_K_BLOCK_SIZE;
            dot_fn = kquant::DotQ6KInt8Q16;
            break;
        default:
            throw std::invalid_argument("Tensor is not a supported K-quant matrix: " +
                                        weight.info.name);
    }

    const size_t blocks_per_row = (input_size + kquant::QK_K - 1) / kquant::QK_K;
    const size_t row_bytes = blocks_per_row * block_bytes;
    const size_t requested_outputs =
        max_outputs == 0 ? output_size : std::min(max_outputs, output_size);
    if (weight.data.size() < row_bytes * output_size) {
        throw std::runtime_error("K-quant tensor data is truncated: " + weight.info.name);
    }

    std::vector<int64_t> output(requested_outputs, 0);
    for (size_t row = 0; row < requested_outputs; ++row) {
        int64_t acc = 0;
        const uint8_t* row_base = weight.data.data() + row * row_bytes;
        for (size_t block = 0; block < blocks_per_row; ++block) {
            const size_t start = block * kquant::QK_K;
            const size_t count = std::min(kquant::QK_K, input_size - start);
            acc += dot_fn(row_base + block * block_bytes, input.data() + start, count, 1);
        }
        output[row] = acc;
    }

    return output;
}

QuantizedActivation QuantizeQ8_8ToInt8(const std::vector<int16_t>& input) {
    QuantizedActivation out;
    out.values.resize(input.size(), 0);

    int64_t max_abs = 0;
    for (int16_t value : input) {
        const int64_t wide = value;
        const int64_t abs_value = wide < 0 ? -wide : wide;
        max_abs = std::max(max_abs, abs_value);
    }

    while (max_abs > 127 && out.right_shift < 15) {
        max_abs = RoundShiftSigned(max_abs, 1);
        ++out.right_shift;
    }

    for (size_t i = 0; i < input.size(); ++i) {
        const int64_t shifted = RoundShiftSigned(input[i], out.right_shift);
        out.values[i] = ClampSymmetricI8(shifted, &out.saturated);
    }

    return out;
}

std::vector<int32_t> WeightToQ16(const LoadedWeight& weight) {
    const size_t n =  weight.info.dimensions.empty() ? 0 : [&]() {
        size_t count = 1;
        for (uint64_t dim : weight.info.dimensions) {
            count *= static_cast<size_t>(dim);
        }
        return count;
    }();

    std::vector<int32_t> out(n, 0);
    switch (weight.info.dtype) {
        case GGMLType::F32: {
            if (weight.data.size() < n * sizeof(uint32_t)) {
                throw std::runtime_error("F32 tensor data is truncated: " + weight.info.name);
            }
            for (size_t i = 0; i < n; ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, weight.data.data() + i * sizeof(uint32_t), sizeof(bits));
                out[i] = kquant::Float32BitsToQ16(bits);
            }
            return out;
        }
        case GGMLType::F16: {
            if (weight.data.size() < n * sizeof(uint16_t)) {
                throw std::runtime_error("F16 tensor data is truncated: " + weight.info.name);
            }
            for (size_t i = 0; i < n; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, weight.data.data() + i * sizeof(uint16_t), sizeof(bits));
                out[i] = kquant::HalfToQ16(bits);
            }
            return out;
        }
        case GGMLType::I8: {
            if (weight.data.size() < n) {
                throw std::runtime_error("I8 tensor data is truncated: " + weight.info.name);
            }
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<int32_t>(static_cast<int8_t>(weight.data[i])) << 16;
            }
            return out;
        }
        default:
            throw std::invalid_argument("WeightToQ16 supports only F32/F16/I8 tensors: " +
                                        weight.info.name);
    }
}

std::vector<int32_t> DecodeKQuantRowQ16(const LoadedWeight& weight, size_t row_index) {
    if (weight.info.dimensions.size() < 2) {
        throw std::invalid_argument("DecodeKQuantRowQ16 requires a rank-2 tensor: " +
                                    weight.info.name);
    }
    const size_t width = static_cast<size_t>(weight.info.dimensions[0]);
    const size_t rows = static_cast<size_t>(weight.info.dimensions[1]);
    if (row_index >= rows) {
        throw std::out_of_range("K-quant row index out of range: " + weight.info.name);
    }

    size_t block_bytes = 0;
    void (*decode_fn)(const uint8_t*, int32_t*, size_t) = nullptr;
    switch (weight.info.dtype) {
        case GGMLType::Q4_K:
            block_bytes = kquant::Q4_K_BLOCK_SIZE;
            decode_fn = kquant::DecodeQ4KBlockQ16;
            break;
        case GGMLType::Q5_K:
            block_bytes = kquant::Q5_K_BLOCK_SIZE;
            decode_fn = kquant::DecodeQ5KBlockQ16;
            break;
        case GGMLType::Q6_K:
            block_bytes = kquant::Q6_K_BLOCK_SIZE;
            decode_fn = kquant::DecodeQ6KBlockQ16;
            break;
        default:
            throw std::invalid_argument("Tensor is not a supported K-quant matrix: " +
                                        weight.info.name);
    }

    const size_t blocks_per_row = (width + kquant::QK_K - 1) / kquant::QK_K;
    const size_t row_bytes = blocks_per_row * block_bytes;
    if (weight.data.size() < row_bytes * rows) {
        throw std::runtime_error("K-quant tensor data is truncated: " + weight.info.name);
    }

    std::vector<int32_t> out(width, 0);
    const uint8_t* row = weight.data.data() + row_index * row_bytes;
    for (size_t block = 0; block < blocks_per_row; ++block) {
        const size_t start = block * kquant::QK_K;
        const size_t count = std::min(kquant::QK_K, width - start);
        decode_fn(row + block * block_bytes, out.data() + start, count);
    }
    return out;
}

std::vector<int64_t> ProjectKQuantQ8_8ToQ16(
    const LoadedWeight& weight,
    const std::vector<int16_t>& input_q8_8,
    size_t max_outputs) {
    QuantizedActivation qa = QuantizeQ8_8ToInt8(input_q8_8);
    std::vector<int64_t> raw = MatVecKQuantInt8Q16(weight, qa.values, max_outputs);

    const int rescale_shift = static_cast<int>(qa.source_fraction_bits);
    const int64_t rescale_mul = int64_t{1} << qa.right_shift;
    for (auto& value : raw) {
        value = RoundShiftSigned(value * rescale_mul, static_cast<uint8_t>(rescale_shift));
    }

    return raw;
}

QwenWeightLoader::QwenWeightLoader(const std::string& model_path) {
    WeightLoader::Config cfg;
    cfg.lazy_load = true;
    cfg.cache_dequantized = false;
    loader_ = std::make_unique<WeightLoader>(cfg);
    if (!loader_->Open(model_path)) {
        throw std::runtime_error("Failed to open GGUF model: " + model_path);
    }
}

bool QwenWeightLoader::LoadAllMetadataOnly() {
    return !loader_->GetWeightInfos().empty();
}

std::shared_ptr<LoadedWeight> QwenWeightLoader::LoadWeight(
    const std::string& name,
    bool dequantize) {
    return loader_->LoadWeight(name, dequantize);
}

std::shared_ptr<LoadedWeight> QwenWeightLoader::GetWeight(
    const std::string& name,
    bool dequantize) {
    return loader_->LoadWeight(name, dequantize);
}

std::shared_ptr<LoadedWeight> QwenWeightLoader::GetTokenEmbedding(bool dequantize) {
    return GetWeight("token_embd.weight", dequantize);
}

std::shared_ptr<LoadedWeight> QwenWeightLoader::GetOutputLayer(bool dequantize) {
    return GetWeight("output.weight", dequantize);
}

std::shared_ptr<LoadedWeight> QwenWeightLoader::GetAttentionQKV(
    int64_t layer_idx,
    bool dequantize) {
    return GetWeight("blk." + std::to_string(layer_idx) + ".attn_qkv.weight", dequantize);
}

std::shared_ptr<LoadedWeight> QwenWeightLoader::GetAttentionOutput(
    int64_t layer_idx,
    bool dequantize) {
    return GetWeight("blk." + std::to_string(layer_idx) + ".attn_output.weight", dequantize);
}

QwenWeightLoader::FFNWeights QwenWeightLoader::GetFFNWeights(
    int64_t layer_idx,
    bool dequantize) {
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    return {GetWeight(prefix + "ffn_gate.weight", dequantize),
            GetWeight(prefix + "ffn_up.weight", dequantize),
            GetWeight(prefix + "ffn_down.weight", dequantize)};
}

QwenWeightLoader::NormWeights QwenWeightLoader::GetNormWeights(
    int64_t layer_idx,
    bool dequantize) {
    const std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    return {GetWeight(prefix + "attn_norm.weight", dequantize),
            GetWeight(prefix + "post_attention_norm.weight", dequantize)};
}

QwenWeightLoader::LayerWeights QwenWeightLoader::GetLayerWeights(
    int64_t layer_idx,
    bool dequantize) {
    return {GetAttentionQKV(layer_idx, dequantize),
            GetAttentionOutput(layer_idx, dequantize),
            GetFFNWeights(layer_idx, dequantize),
            GetNormWeights(layer_idx, dequantize)};
}

} // namespace gguf
} // namespace dca
