#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace dca {
namespace gguf {

struct GGUFHeader {
    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_kv_count = 0;

    bool IsValid() const { return magic == 0x46554747; }
};

enum class GGUFValueType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

enum class GGMLType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
};

struct GGUFMetadataValue {
    GGUFValueType type = GGUFValueType::UINT8;
    uint64_t unsigned_value = 0;
    int64_t signed_value = 0;
    double float_value = 0.0;
    bool bool_value = false;
    std::string string_value;
    GGUFValueType array_type = GGUFValueType::UINT8;
    std::vector<GGUFMetadataValue> array_values;

    bool IsInt() const;
    bool IsUInt() const;
    bool IsFloat() const;
    bool IsString() const { return type == GGUFValueType::STRING; }
    bool IsArray() const { return type == GGUFValueType::ARRAY; }

    int64_t AsInt64() const;
    uint64_t AsUInt64() const;
    double AsDouble() const;
    const std::string& AsString() const;
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    std::vector<uint64_t> dimensions;
    GGMLType dtype = GGMLType::F32;
    uint64_t offset = 0;  // relative to tensor data section

    size_t GetElementCount() const;
    size_t GetByteSize() const;
    bool IsQuantized() const;
    std::string TypeName() const;
};

struct QwenConfig {
    int64_t hidden_size = 2048;
    int64_t num_layers = 24;
    int64_t num_heads = 8;
    int64_t num_kv_heads = 2;
    int64_t head_dim = 256;
    int64_t intermediate_size = 6144;
    int64_t max_position_embeddings = 262144;
    double rope_theta = 10000000.0;
    double rope_scaling = 1.0;
    int64_t vocab_size = 248320;
    double rms_norm_eps = 1.0e-6;

    static QwenConfig FromMetadata(
        const std::unordered_map<std::string, GGUFMetadataValue>& metadata);
};

struct QuantizationInfo {
    GGMLType dtype = GGMLType::F32;
    int block_size = 1;
    int type_size = 4;
    int bits_per_weight = 32;
    bool has_scale = false;
    bool has_min = false;

    static QuantizationInfo FromDtype(GGMLType dtype);
};

class TensorDataReader {
    GGUFTensorInfo info_;
    const std::vector<uint8_t>& data_;

public:
    TensorDataReader(const GGUFTensorInfo& info, const std::vector<uint8_t>& data)
        : info_(info), data_(data) {}

    std::vector<int8_t> ReadQ4_K() const;
    std::vector<int8_t> ReadQ5_K() const;
    std::vector<int8_t> ReadQ6_K() const;
    std::vector<int8_t> ReadQ8_0() const;
    std::vector<float> ReadF16() const;
    std::vector<float> ReadF32() const;
};

class GGUFReader {
    std::string path_;
    std::ifstream file_;
    GGUFHeader header_;
    uint64_t tensor_data_offset_ = 0;
    uint64_t alignment_ = 32;
    std::unordered_map<std::string, GGUFMetadataValue> metadata_;
    std::unordered_map<std::string, GGUFTensorInfo> tensor_infos_;

public:
    explicit GGUFReader(const std::string& path);
    ~GGUFReader();

    bool Open();
    void Close();
    bool IsOpen() const { return file_.is_open(); }

    bool ReadHeader();
    bool ReadMetadata();
    bool ReadTensorInfos();

    const GGUFHeader& GetHeader() const { return header_; }
    uint64_t GetTensorDataOffset() const { return tensor_data_offset_; }
    uint64_t GetAlignment() const { return alignment_; }

    const std::unordered_map<std::string, GGUFMetadataValue>& GetMetadata() const {
        return metadata_;
    }
    bool HasMetadata(const std::string& key) const;
    const GGUFMetadataValue& GetMetadata(const std::string& key) const;

    const std::unordered_map<std::string, GGUFTensorInfo>& GetTensorInfos() const {
        return tensor_infos_;
    }
    bool HasTensor(const std::string& name) const;
    const GGUFTensorInfo& GetTensorInfo(const std::string& name) const;
    std::vector<uint8_t> LoadTensor(const std::string& name);

    QwenConfig GetQwenConfig() const;
    bool Validate() const;

private:
    template<typename T>
    T ReadScalar();

    std::string ReadString();
    GGUFMetadataValue ReadMetadataValue(GGUFValueType type);
    GGUFTensorInfo ReadTensorInfo();
};

} // namespace gguf
} // namespace dca
