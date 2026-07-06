#include "gguf.hpp"
#include "k_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace dca {
namespace gguf {

namespace {

uint64_t AlignTo(uint64_t value, uint64_t alignment) {
    if (alignment == 0) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}

float HalfToFloat(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000)) << 16;
    uint32_t exp = (h & 0x7C00) >> 10;
    uint32_t mant = h & 0x03FF;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FF;
            out = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

int8_t ClampI8(int32_t v) {
    return static_cast<int8_t>(std::clamp(v, -128, 127));
}

int32_t RoundQ16ToI32(int64_t value) {
    const int64_t half = int64_t{1} << 15;
    if (value >= 0) return static_cast<int32_t>((value + half) >> 16);
    return static_cast<int32_t>(-(((-value) + half) >> 16));
}

int8_t Q16ToI8(int64_t value) {
    return ClampI8(RoundQ16ToI32(value));
}

void GetScaleMinK4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

} // namespace

bool GGUFMetadataValue::IsInt() const {
    return type == GGUFValueType::INT8 || type == GGUFValueType::INT16 ||
           type == GGUFValueType::INT32 || type == GGUFValueType::INT64;
}

bool GGUFMetadataValue::IsUInt() const {
    return type == GGUFValueType::UINT8 || type == GGUFValueType::UINT16 ||
           type == GGUFValueType::UINT32 || type == GGUFValueType::UINT64;
}

bool GGUFMetadataValue::IsFloat() const {
    return type == GGUFValueType::FLOAT32 || type == GGUFValueType::FLOAT64;
}

int64_t GGUFMetadataValue::AsInt64() const {
    if (IsInt()) return signed_value;
    if (IsUInt()) return static_cast<int64_t>(unsigned_value);
    throw std::runtime_error("GGUF metadata value is not an integer");
}

uint64_t GGUFMetadataValue::AsUInt64() const {
    if (IsUInt()) return unsigned_value;
    if (IsInt() && signed_value >= 0) return static_cast<uint64_t>(signed_value);
    throw std::runtime_error("GGUF metadata value is not an unsigned integer");
}

double GGUFMetadataValue::AsDouble() const {
    if (IsFloat()) return float_value;
    if (IsInt()) return static_cast<double>(signed_value);
    if (IsUInt()) return static_cast<double>(unsigned_value);
    throw std::runtime_error("GGUF metadata value is not numeric");
}

const std::string& GGUFMetadataValue::AsString() const {
    if (!IsString()) throw std::runtime_error("GGUF metadata value is not a string");
    return string_value;
}

size_t GGUFTensorInfo::GetElementCount() const {
    size_t count = 1;
    for (uint64_t dim : dimensions) {
        if (dim == 0) return 0;
        if (count > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
            throw std::overflow_error("GGUF tensor element count overflow");
        }
        count *= static_cast<size_t>(dim);
    }
    return count;
}

size_t GGUFTensorInfo::GetByteSize() const {
    const auto qi = QuantizationInfo::FromDtype(dtype);
    const size_t elements = GetElementCount();
    const size_t blocks = (elements + qi.block_size - 1) / qi.block_size;
    return blocks * static_cast<size_t>(qi.type_size);
}

bool GGUFTensorInfo::IsQuantized() const {
    return QuantizationInfo::FromDtype(dtype).bits_per_weight < 16;
}

std::string GGUFTensorInfo::TypeName() const {
    switch (dtype) {
        case GGMLType::F32: return "F32";
        case GGMLType::F16: return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q5_0: return "Q5_0";
        case GGMLType::Q5_1: return "Q5_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q8_1: return "Q8_1";
        case GGMLType::Q2_K: return "Q2_K";
        case GGMLType::Q3_K: return "Q3_K";
        case GGMLType::Q4_K: return "Q4_K";
        case GGMLType::Q5_K: return "Q5_K";
        case GGMLType::Q6_K: return "Q6_K";
        default: return "UNKNOWN";
    }
}

QwenConfig QwenConfig::FromMetadata(
    const std::unordered_map<std::string, GGUFMetadataValue>& metadata) {
    QwenConfig cfg;

    auto get_int = [&](std::initializer_list<const char*> keys, int64_t fallback) {
        for (const char* key : keys) {
            auto it = metadata.find(key);
            if (it != metadata.end()) return it->second.AsInt64();
        }
        return fallback;
    };

    auto get_float = [&](std::initializer_list<const char*> keys, double fallback) {
        for (const char* key : keys) {
            auto it = metadata.find(key);
            if (it != metadata.end()) return it->second.AsDouble();
        }
        return fallback;
    };

    cfg.hidden_size = get_int({"qwen35.embedding_length", "qwen2.embedding_length",
                               "qwen2.hidden_size"}, cfg.hidden_size);
    cfg.num_layers = get_int({"qwen35.block_count", "qwen2.block_count",
                              "qwen2.num_hidden_layers"}, cfg.num_layers);
    cfg.num_heads = get_int({"qwen35.attention.head_count", "qwen2.attention.head_count",
                             "qwen2.num_attention_heads"}, cfg.num_heads);
    cfg.num_kv_heads = get_int({"qwen35.attention.head_count_kv",
                                "qwen2.attention.head_count_kv",
                                "qwen2.num_key_value_heads"}, cfg.num_kv_heads);
    cfg.intermediate_size = get_int({"qwen35.feed_forward_length",
                                     "qwen2.feed_forward_length",
                                     "qwen2.intermediate_size"}, cfg.intermediate_size);
    cfg.max_position_embeddings = get_int({"qwen35.context_length",
                                           "qwen2.context_length",
                                           "qwen2.max_position_embeddings"},
                                          cfg.max_position_embeddings);
    cfg.rope_theta = get_float({"qwen35.rope.freq_base", "qwen2.rope.freq_base",
                                "qwen2.rope_theta"}, cfg.rope_theta);
    cfg.rms_norm_eps = get_float({"qwen35.attention.layer_norm_rms_epsilon",
                                  "qwen2.attention.layer_norm_rms_epsilon",
                                  "qwen2.rms_norm_eps"}, cfg.rms_norm_eps);

    auto vocab_it = metadata.find("tokenizer.ggml.tokens");
    if (vocab_it != metadata.end() && vocab_it->second.IsArray()) {
        cfg.vocab_size = static_cast<int64_t>(vocab_it->second.array_values.size());
    } else {
        cfg.vocab_size = get_int({"qwen35.vocab_size", "qwen2.vocab_size", "vocab_size"},
                                 cfg.vocab_size);
    }

    cfg.head_dim = get_int({"qwen35.attention.key_length", "qwen2.attention.key_length"},
                           cfg.hidden_size / std::max<int64_t>(cfg.num_heads, 1));
    return cfg;
}

QuantizationInfo QuantizationInfo::FromDtype(GGMLType dtype) {
    QuantizationInfo q;
    q.dtype = dtype;

    switch (dtype) {
        case GGMLType::F32: q = {dtype, 1, 4, 32, false, false}; break;
        case GGMLType::F16: q = {dtype, 1, 2, 16, false, false}; break;
        case GGMLType::Q4_0: q = {dtype, 32, 18, 4, true, false}; break;
        case GGMLType::Q4_1: q = {dtype, 32, 20, 4, true, true}; break;
        case GGMLType::Q5_0: q = {dtype, 32, 22, 5, true, false}; break;
        case GGMLType::Q5_1: q = {dtype, 32, 24, 5, true, true}; break;
        case GGMLType::Q8_0: q = {dtype, 32, 34, 8, true, false}; break;
        case GGMLType::Q8_1: q = {dtype, 32, 40, 8, true, true}; break;
        case GGMLType::Q2_K: q = {dtype, 256, 84, 2, true, true}; break;
        case GGMLType::Q3_K: q = {dtype, 256, 110, 3, true, true}; break;
        case GGMLType::Q4_K: q = {dtype, 256, 144, 4, true, true}; break;
        case GGMLType::Q5_K: q = {dtype, 256, 176, 5, true, true}; break;
        case GGMLType::Q6_K: q = {dtype, 256, 210, 6, true, false}; break;
        case GGMLType::I8: q = {dtype, 1, 1, 8, false, false}; break;
        case GGMLType::I16: q = {dtype, 1, 2, 16, false, false}; break;
        case GGMLType::I32: q = {dtype, 1, 4, 32, false, false}; break;
        case GGMLType::I64: q = {dtype, 1, 8, 64, false, false}; break;
        case GGMLType::F64: q = {dtype, 1, 8, 64, false, false}; break;
        default: q = {dtype, 1, 4, 32, false, false}; break;
    }
    return q;
}

std::vector<int8_t> TensorDataReader::ReadQ8_0() const {
    const size_t n = info_.GetElementCount();
    std::vector<int8_t> out(n, 0);

    size_t src = 0;
    size_t dst = 0;
    while (dst < n && src + 34 <= data_.size()) {
        uint16_t d_half = 0;
        std::memcpy(&d_half, data_.data() + src, sizeof(d_half));
        src += 2;
        const int32_t d = kquant::HalfToQ16(d_half);

        const size_t count = std::min<size_t>(32, n - dst);
        for (size_t i = 0; i < count; ++i) {
            int8_t q = static_cast<int8_t>(data_[src + i]);
            out[dst + i] = Q16ToI8(static_cast<int64_t>(q) * d);
        }
        src += 32;
        dst += count;
    }
    return out;
}

std::vector<int8_t> TensorDataReader::ReadQ4_K() const {
    const size_t n = info_.GetElementCount();
    std::vector<int8_t> out(n, 0);

    size_t src = 0;
    size_t dst = 0;
    while (dst < n && src + 144 <= data_.size()) {
        uint16_t d_half = 0;
        uint16_t dmin_half = 0;
        std::memcpy(&d_half, data_.data() + src, sizeof(d_half));
        std::memcpy(&dmin_half, data_.data() + src + 2, sizeof(dmin_half));
        src += 4;

        const int32_t d = kquant::HalfToQ16(d_half);
        const int32_t dmin = kquant::HalfToQ16(dmin_half);
        const uint8_t* scales = data_.data() + src;
        src += 12;
        const uint8_t* qs = data_.data() + src;
        src += 128;

        int scale_idx = 0;
        size_t q_offset = 0;
        for (int group64 = 0; group64 < 4 && dst < n; ++group64) {
            uint8_t sc = 0;
            uint8_t minv = 0;
            GetScaleMinK4(scale_idx++, scales, sc, minv);
            const int64_t d1 = static_cast<int64_t>(d) * sc;
            const int64_t m1 = static_cast<int64_t>(dmin) * minv;
            GetScaleMinK4(scale_idx++, scales, sc, minv);
            const int64_t d2 = static_cast<int64_t>(d) * sc;
            const int64_t m2 = static_cast<int64_t>(dmin) * minv;

            for (int l = 0; l < 32 && dst < n; ++l) {
                const int q4 = qs[q_offset + static_cast<size_t>(l)] & 0x0F;
                out[dst++] = Q16ToI8(d1 * q4 - m1);
            }
            for (int l = 0; l < 32 && dst < n; ++l) {
                const int q4 = qs[q_offset + static_cast<size_t>(l)] >> 4;
                out[dst++] = Q16ToI8(d2 * q4 - m2);
            }
            q_offset += 32;
        }
    }
    return out;
}

std::vector<int8_t> TensorDataReader::ReadQ5_K() const {
    const size_t n = info_.GetElementCount();
    std::vector<int8_t> out(n, 0);

    size_t src = 0;
    size_t dst = 0;
    while (dst < n && src + 176 <= data_.size()) {
        uint16_t d_half = 0;
        uint16_t dmin_half = 0;
        std::memcpy(&d_half, data_.data() + src, sizeof(d_half));
        std::memcpy(&dmin_half, data_.data() + src + 2, sizeof(dmin_half));
        src += 4;

        const int32_t d = kquant::HalfToQ16(d_half);
        const int32_t dmin = kquant::HalfToQ16(dmin_half);
        const uint8_t* scales = data_.data() + src;
        src += 12;
        const uint8_t* qh = data_.data() + src;
        src += 32;
        const uint8_t* ql = data_.data() + src;
        src += 128;

        int scale_idx = 0;
        size_t q_offset = 0;
        uint8_t high_low = 1;
        uint8_t high_high = 2;
        for (int group64 = 0; group64 < 4 && dst < n; ++group64) {
            uint8_t sc = 0;
            uint8_t minv = 0;
            GetScaleMinK4(scale_idx++, scales, sc, minv);
            const int64_t d1 = static_cast<int64_t>(d) * sc;
            const int64_t m1 = static_cast<int64_t>(dmin) * minv;
            GetScaleMinK4(scale_idx++, scales, sc, minv);
            const int64_t d2 = static_cast<int64_t>(d) * sc;
            const int64_t m2 = static_cast<int64_t>(dmin) * minv;

            for (int l = 0; l < 32 && dst < n; ++l) {
                int q = ql[q_offset + static_cast<size_t>(l)] & 0x0F;
                if ((qh[l] & high_low) != 0) q += 16;
                out[dst++] = Q16ToI8(d1 * q - m1);
            }
            for (int l = 0; l < 32 && dst < n; ++l) {
                int q = ql[q_offset + static_cast<size_t>(l)] >> 4;
                if ((qh[l] & high_high) != 0) q += 16;
                out[dst++] = Q16ToI8(d2 * q - m2);
            }
            q_offset += 32;
            high_low <<= 2;
            high_high <<= 2;
        }
    }

    return out;
}

std::vector<int8_t> TensorDataReader::ReadQ6_K() const {
    const size_t n = info_.GetElementCount();
    std::vector<int8_t> out(n, 0);

    size_t src = 0;
    size_t dst = 0;
    while (dst < n && src + 210 <= data_.size()) {
        const uint8_t* ql = data_.data() + src;
        src += 128;
        const uint8_t* qh = data_.data() + src;
        src += 64;
        const int8_t* scales = reinterpret_cast<const int8_t*>(data_.data() + src);
        src += 16;
        uint16_t d_half = 0;
        std::memcpy(&d_half, data_.data() + src, sizeof(d_half));
        src += 2;

        const int32_t d = kquant::HalfToQ16(d_half);
        size_t ql_offset = 0;
        size_t qh_offset = 0;
        int scale_offset = 0;
        for (int half_block = 0; half_block < 2 && dst < n; ++half_block) {
            int8_t values[128]{};
            for (int l = 0; l < 32; ++l) {
                const uint8_t low0 = ql[ql_offset + static_cast<size_t>(l)];
                const uint8_t low1 = ql[ql_offset + 32u + static_cast<size_t>(l)];
                const uint8_t high = qh[qh_offset + static_cast<size_t>(l)];

                values[l] = static_cast<int8_t>(
                    ((low0 & 0x0F) | (((high >> 0) & 0x03) << 4)) - 32);
                values[l + 32] = static_cast<int8_t>(
                    ((low1 & 0x0F) | (((high >> 2) & 0x03) << 4)) - 32);
                values[l + 64] = static_cast<int8_t>(
                    ((low0 >> 4) | (((high >> 4) & 0x03) << 4)) - 32);
                values[l + 96] = static_cast<int8_t>(
                    ((low1 >> 4) | (((high >> 6) & 0x03) << 4)) - 32);
            }

            for (int l = 0; l < 128 && dst < n; ++l) {
                const int scale_idx = scale_offset + (l / 16);
                const int64_t value = static_cast<int64_t>(d) * scales[scale_idx] * values[l];
                out[dst++] = Q16ToI8(value);
            }

            ql_offset += 64;
            qh_offset += 32;
            scale_offset += 8;
        }
    }

    return out;
}

std::vector<float> TensorDataReader::ReadF16() const {
    if (info_.dtype != GGMLType::F16) {
        throw std::runtime_error("Tensor is not F16");
    }
    const size_t n = info_.GetElementCount();
    if (data_.size() < n * sizeof(uint16_t)) {
        throw std::runtime_error("Tensor data is truncated");
    }
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        uint16_t half = 0;
        std::memcpy(&half, data_.data() + i * sizeof(uint16_t), sizeof(half));
        out[i] = HalfToFloat(half);
    }
    return out;
}

std::vector<float> TensorDataReader::ReadF32() const {
    if (info_.dtype != GGMLType::F32) {
        throw std::runtime_error("Tensor is not F32");
    }
    const size_t n = info_.GetElementCount();
    if (data_.size() < n * sizeof(float)) {
        throw std::runtime_error("Tensor data is truncated");
    }
    std::vector<float> out(n);
    std::memcpy(out.data(), data_.data(), n * sizeof(float));
    return out;
}

GGUFReader::GGUFReader(const std::string& path) : path_(path) {}

GGUFReader::~GGUFReader() {
    Close();
}

bool GGUFReader::Open() {
    file_.open(path_, std::ios::binary);
    return file_.is_open();
}

void GGUFReader::Close() {
    if (file_.is_open()) file_.close();
}

template<typename T>
T GGUFReader::ReadScalar() {
    T value{};
    file_.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!file_) throw std::runtime_error("Unexpected end of GGUF file");
    return value;
}

std::string GGUFReader::ReadString() {
    const uint64_t len = ReadScalar<uint64_t>();
    std::string s(static_cast<size_t>(len), '\0');
    if (len > 0) {
        file_.read(&s[0], static_cast<std::streamsize>(len));
        if (!file_) throw std::runtime_error("Unexpected end of GGUF string");
    }
    return s;
}

bool GGUFReader::ReadHeader() {
    if (!IsOpen()) return false;
    header_.magic = ReadScalar<uint32_t>();
    header_.version = ReadScalar<uint32_t>();
    header_.tensor_count = ReadScalar<uint64_t>();
    header_.metadata_kv_count = ReadScalar<uint64_t>();
    return header_.IsValid();
}

GGUFMetadataValue GGUFReader::ReadMetadataValue(GGUFValueType type) {
    GGUFMetadataValue v;
    v.type = type;

    switch (type) {
        case GGUFValueType::UINT8: v.unsigned_value = ReadScalar<uint8_t>(); break;
        case GGUFValueType::INT8: v.signed_value = ReadScalar<int8_t>(); break;
        case GGUFValueType::UINT16: v.unsigned_value = ReadScalar<uint16_t>(); break;
        case GGUFValueType::INT16: v.signed_value = ReadScalar<int16_t>(); break;
        case GGUFValueType::UINT32: v.unsigned_value = ReadScalar<uint32_t>(); break;
        case GGUFValueType::INT32: v.signed_value = ReadScalar<int32_t>(); break;
        case GGUFValueType::FLOAT32: v.float_value = ReadScalar<float>(); break;
        case GGUFValueType::BOOL: v.bool_value = ReadScalar<uint8_t>() != 0; break;
        case GGUFValueType::STRING: v.string_value = ReadString(); break;
        case GGUFValueType::UINT64: v.unsigned_value = ReadScalar<uint64_t>(); break;
        case GGUFValueType::INT64: v.signed_value = ReadScalar<int64_t>(); break;
        case GGUFValueType::FLOAT64: v.float_value = ReadScalar<double>(); break;
        case GGUFValueType::ARRAY: {
            v.array_type = static_cast<GGUFValueType>(ReadScalar<uint32_t>());
            const uint64_t n = ReadScalar<uint64_t>();
            v.array_values.reserve(static_cast<size_t>(n));
            for (uint64_t i = 0; i < n; ++i) {
                v.array_values.push_back(ReadMetadataValue(v.array_type));
            }
            break;
        }
        default:
            throw std::runtime_error("Unknown GGUF metadata value type");
    }

    return v;
}

bool GGUFReader::ReadMetadata() {
    if (!IsOpen() || !header_.IsValid()) return false;

    metadata_.clear();
    for (uint64_t i = 0; i < header_.metadata_kv_count; ++i) {
        std::string key = ReadString();
        auto type = static_cast<GGUFValueType>(ReadScalar<uint32_t>());
        metadata_.emplace(std::move(key), ReadMetadataValue(type));
    }

    auto align_it = metadata_.find("general.alignment");
    if (align_it != metadata_.end()) {
        alignment_ = align_it->second.AsUInt64();
        if (alignment_ == 0) alignment_ = 32;
    }

    return true;
}

GGUFTensorInfo GGUFReader::ReadTensorInfo() {
    GGUFTensorInfo info;
    info.name = ReadString();
    info.n_dims = ReadScalar<uint32_t>();
    info.dimensions.reserve(info.n_dims);
    for (uint32_t i = 0; i < info.n_dims; ++i) {
        info.dimensions.push_back(ReadScalar<uint64_t>());
    }
    info.dtype = static_cast<GGMLType>(ReadScalar<uint32_t>());
    info.offset = ReadScalar<uint64_t>();
    return info;
}

bool GGUFReader::ReadTensorInfos() {
    if (!IsOpen() || !header_.IsValid()) return false;

    tensor_infos_.clear();
    for (uint64_t i = 0; i < header_.tensor_count; ++i) {
        GGUFTensorInfo info = ReadTensorInfo();
        tensor_infos_.emplace(info.name, std::move(info));
    }

    const auto pos = static_cast<uint64_t>(file_.tellg());
    tensor_data_offset_ = AlignTo(pos, alignment_);
    return true;
}

bool GGUFReader::HasMetadata(const std::string& key) const {
    return metadata_.find(key) != metadata_.end();
}

const GGUFMetadataValue& GGUFReader::GetMetadata(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) throw std::runtime_error("Metadata not found: " + key);
    return it->second;
}

bool GGUFReader::HasTensor(const std::string& name) const {
    return tensor_infos_.find(name) != tensor_infos_.end();
}

const GGUFTensorInfo& GGUFReader::GetTensorInfo(const std::string& name) const {
    auto it = tensor_infos_.find(name);
    if (it == tensor_infos_.end()) throw std::runtime_error("Tensor not found: " + name);
    return it->second;
}

std::vector<uint8_t> GGUFReader::LoadTensor(const std::string& name) {
    const auto& info = GetTensorInfo(name);
    const size_t size = info.GetByteSize();
    std::vector<uint8_t> data(size);

    const auto current = file_.tellg();
    const uint64_t absolute_offset = tensor_data_offset_ + info.offset;
    file_.seekg(static_cast<std::streamoff>(absolute_offset), std::ios::beg);
    file_.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!file_) {
        file_.clear();
        file_.seekg(current);
        throw std::runtime_error("Failed to read tensor data: " + name);
    }
    file_.seekg(current);
    return data;
}

QwenConfig GGUFReader::GetQwenConfig() const {
    return QwenConfig::FromMetadata(metadata_);
}

bool GGUFReader::Validate() const {
    return header_.IsValid() && !metadata_.empty() && !tensor_infos_.empty() &&
           tensor_data_offset_ > 0;
}

} // namespace gguf
} // namespace dca
