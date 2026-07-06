#include "../src/dca_tensor/integer_matmul.hpp"
#include "../src/gguf_reader/k_quant.hpp"
#include "../src/gguf_reader/weight_loader.hpp"
#include "../src/model/qwen3_5.hpp"
#include "../src/tokenizer/qwen_vocab.hpp"
#include "../src/transformer/dca_layer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace dca;

namespace {

[[noreturn]] void Fail(const std::string& message) {
    throw std::runtime_error(message);
}

void Expect(bool condition, const std::string& message) {
    if (!condition) Fail(message);
}

template<typename T, typename U>
void ExpectEq(const std::string& label, T actual, U expected) {
    if (actual != static_cast<T>(expected)) {
        std::ostringstream oss;
        oss << label << " expected " << expected << " but got " << actual;
        Fail(oss.str());
    }
}

void ExpectIds(
    const std::string& label,
    const std::vector<int>& actual,
    const std::vector<int>& expected) {
    if (actual == expected) return;
    std::ostringstream oss;
    oss << label << " expected [";
    for (size_t i = 0; i < expected.size(); ++i) {
        if (i > 0) oss << ",";
        oss << expected[i];
    }
    oss << "] but got [";
    for (size_t i = 0; i < actual.size(); ++i) {
        if (i > 0) oss << ",";
        oss << actual[i];
    }
    oss << "]";
    Fail(oss.str());
}

uint64_t AlignToLocal(uint64_t value, uint64_t alignment) {
    if (alignment == 0) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}

std::string Utf8FromCodePointLocal(uint32_t cp) {
    std::string out;
    if (cp <= 0x7f) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
    return out;
}

std::string ByteToUnicodeSymbolLocal(uint8_t byte) {
    uint32_t extra = 0;
    for (uint32_t b = 0; b <= byte; ++b) {
        const bool direct =
            (b >= 33 && b <= 126) ||
            (b >= 161 && b <= 172) ||
            (b >= 174 && b <= 255);
        if (b == byte) return Utf8FromCodePointLocal(direct ? b : 256 + extra);
        if (!direct) ++extra;
    }
    return {};
}

std::vector<int> ByteIds(const std::string& text) {
    std::vector<int> out;
    out.reserve(text.size());
    for (uint8_t byte : text) out.push_back(static_cast<int>(byte));
    return out;
}

template<typename T>
void WriteScalar(std::ofstream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    if (!out) Fail("failed to write synthetic GGUF scalar");
}

void WriteString(std::ofstream& out, const std::string& value) {
    WriteScalar<uint64_t>(out, static_cast<uint64_t>(value.size()));
    if (!value.empty()) out.write(value.data(), static_cast<std::streamsize>(value.size()));
    if (!out) Fail("failed to write synthetic GGUF string");
}

void WriteMetadataHeader(
    std::ofstream& out,
    const std::string& key,
    gguf::GGUFValueType type) {
    WriteString(out, key);
    WriteScalar<uint32_t>(out, static_cast<uint32_t>(type));
}

void WriteMetadataString(std::ofstream& out, const std::string& key, const std::string& value) {
    WriteMetadataHeader(out, key, gguf::GGUFValueType::STRING);
    WriteString(out, value);
}

void WriteMetadataInt32(std::ofstream& out, const std::string& key, int32_t value) {
    WriteMetadataHeader(out, key, gguf::GGUFValueType::INT32);
    WriteScalar<int32_t>(out, value);
}

void WriteMetadataUInt32(std::ofstream& out, const std::string& key, uint32_t value) {
    WriteMetadataHeader(out, key, gguf::GGUFValueType::UINT32);
    WriteScalar<uint32_t>(out, value);
}

void WriteMetadataFloat32(std::ofstream& out, const std::string& key, float value) {
    WriteMetadataHeader(out, key, gguf::GGUFValueType::FLOAT32);
    WriteScalar<float>(out, value);
}

void WriteMetadataStringArray(
    std::ofstream& out,
    const std::string& key,
    const std::vector<std::string>& values) {
    WriteMetadataHeader(out, key, gguf::GGUFValueType::ARRAY);
    WriteScalar<uint32_t>(out, static_cast<uint32_t>(gguf::GGUFValueType::STRING));
    WriteScalar<uint64_t>(out, static_cast<uint64_t>(values.size()));
    for (const auto& value : values) WriteString(out, value);
}

void WriteMetadataInt32Array(
    std::ofstream& out,
    const std::string& key,
    const std::vector<int32_t>& values) {
    WriteMetadataHeader(out, key, gguf::GGUFValueType::ARRAY);
    WriteScalar<uint32_t>(out, static_cast<uint32_t>(gguf::GGUFValueType::INT32));
    WriteScalar<uint64_t>(out, static_cast<uint64_t>(values.size()));
    for (int32_t value : values) WriteScalar<int32_t>(out, value);
}

template<typename T>
void AppendScalar(std::vector<uint8_t>& out, T value) {
    const size_t old_size = out.size();
    out.resize(old_size + sizeof(value));
    std::memcpy(out.data() + old_size, &value, sizeof(value));
}

std::vector<uint8_t> F32Bytes(std::initializer_list<float> values) {
    std::vector<uint8_t> out;
    out.reserve(values.size() * sizeof(float));
    for (float value : values) AppendScalar<float>(out, value);
    return out;
}

std::vector<uint8_t> MakeQ4KOnesBlock() {
    std::vector<uint8_t> block(gguf::kquant::Q4_K_BLOCK_SIZE, 0);
    const uint16_t one_half = 0x3C00;
    std::memcpy(block.data(), &one_half, sizeof(one_half));
    static const uint8_t scales[12] = {1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};
    std::memcpy(block.data() + 4, scales, sizeof(scales));
    std::fill(block.begin() + 16, block.end(), static_cast<uint8_t>(0x11));
    return block;
}

struct SyntheticTensor {
    std::string name;
    std::vector<uint64_t> dims;
    gguf::GGMLType dtype = gguf::GGMLType::F32;
    std::vector<uint8_t> data;
    uint64_t offset = 0;
};

std::vector<std::string> SyntheticTokens() {
    std::vector<std::string> tokens;
    tokens.reserve(266);
    for (int i = 0; i < 256; ++i) {
        tokens.push_back(ByteToUnicodeSymbolLocal(static_cast<uint8_t>(i)));
    }
    tokens.push_back("DC");
    tokens.push_back("DCA");
    tokens.push_back("he");
    tokens.push_back("hel");
    tokens.push_back("hell");
    tokens.push_back("hello");
    tokens.push_back("<|im_start|>");
    tokens.push_back("<|im_end|>");
    tokens.push_back("<think>");
    tokens.push_back("</think>");
    return tokens;
}

std::string WriteSyntheticGGUFFixture() {
    const std::string path = "dca_synthetic_fixture.gguf";
    const auto tokens = SyntheticTokens();
    std::vector<int32_t> token_types(tokens.size(), 1);
    for (size_t i = 262; i < tokens.size(); ++i) token_types[i] = 3;
    const std::vector<std::string> merges = {
        "D C",
        "DC A",
        "h e",
        "he l",
        "hel l",
        "hell o",
    };

    std::vector<SyntheticTensor> tensors;
    std::vector<uint8_t> embedding(4 * tokens.size(), 0);
    for (size_t i = 0; i < embedding.size(); ++i) {
        embedding[i] = static_cast<uint8_t>(static_cast<int8_t>((i % 7) - 3));
    }
    tensors.push_back({"token_embd.weight",
                       {4, static_cast<uint64_t>(tokens.size())},
                       gguf::GGMLType::I8,
                       embedding});
    tensors.push_back({"output_norm.weight", {4}, gguf::GGMLType::F32,
                       F32Bytes({1.0f, 1.0f, 1.0f, 1.0f})});
    tensors.push_back({"blk.0.attn_gate.weight", {256, 1}, gguf::GGMLType::Q4_K,
                       MakeQ4KOnesBlock()});

    uint64_t relative_offset = 0;
    for (auto& tensor : tensors) {
        relative_offset = AlignToLocal(relative_offset, 32);
        tensor.offset = relative_offset;
        relative_offset += static_cast<uint64_t>(tensor.data.size());
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) Fail("failed to create synthetic GGUF fixture");

    WriteScalar<uint32_t>(out, 0x46554747u);
    WriteScalar<uint32_t>(out, 3u);
    WriteScalar<uint64_t>(out, static_cast<uint64_t>(tensors.size()));
    WriteScalar<uint64_t>(out, 21u);

    WriteMetadataUInt32(out, "general.alignment", 32);
    WriteMetadataString(out, "general.architecture", "qwen35");
    WriteMetadataString(out, "general.name", "DCA synthetic GGUF fixture");
    WriteMetadataInt32(out, "qwen35.embedding_length", 4);
    WriteMetadataInt32(out, "qwen35.block_count", 1);
    WriteMetadataInt32(out, "qwen35.attention.head_count", 1);
    WriteMetadataInt32(out, "qwen35.attention.head_count_kv", 1);
    WriteMetadataInt32(out, "qwen35.feed_forward_length", 8);
    WriteMetadataInt32(out, "qwen35.context_length", 64);
    WriteMetadataFloat32(out, "qwen35.rope.freq_base", 10000000.0f);
    WriteMetadataFloat32(out, "qwen35.attention.layer_norm_rms_epsilon", 0.000001f);
    WriteMetadataInt32(out, "qwen35.attention.key_length", 4);
    WriteMetadataString(out, "tokenizer.ggml.model", "gpt2");
    WriteMetadataString(out, "tokenizer.ggml.pre", "qwen35");
    WriteMetadataStringArray(out, "tokenizer.ggml.tokens", tokens);
    WriteMetadataInt32Array(out, "tokenizer.ggml.token_type", token_types);
    WriteMetadataStringArray(out, "tokenizer.ggml.merges", merges);
    WriteMetadataInt32(out, "tokenizer.ggml.eos_token_id", 263);
    WriteMetadataInt32(out, "tokenizer.ggml.padding_token_id", 0);
    WriteMetadataInt32(out, "tokenizer.ggml.bos_token_id", 263);
    WriteMetadataInt32(out, "tokenizer.ggml.unknown_token_id", 0);

    for (const auto& tensor : tensors) {
        WriteString(out, tensor.name);
        WriteScalar<uint32_t>(out, static_cast<uint32_t>(tensor.dims.size()));
        for (uint64_t dim : tensor.dims) WriteScalar<uint64_t>(out, dim);
        WriteScalar<uint32_t>(out, static_cast<uint32_t>(tensor.dtype));
        WriteScalar<uint64_t>(out, tensor.offset);
    }

    uint64_t absolute = static_cast<uint64_t>(out.tellp());
    const uint64_t data_start = AlignToLocal(absolute, 32);
    while (absolute < data_start) {
        out.put('\0');
        ++absolute;
    }

    uint64_t written_relative = 0;
    for (const auto& tensor : tensors) {
        while (written_relative < tensor.offset) {
            out.put('\0');
            ++written_relative;
        }
        if (!tensor.data.empty()) {
            out.write(reinterpret_cast<const char*>(tensor.data.data()),
                      static_cast<std::streamsize>(tensor.data.size()));
            written_relative += static_cast<uint64_t>(tensor.data.size());
        }
    }
    if (!out) Fail("failed to finish synthetic GGUF fixture");
    return path;
}

std::string DimsToString(const std::vector<uint64_t>& dims) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) oss << "x";
        oss << dims[i];
    }
    oss << "]";
    return oss.str();
}

std::string DtypeName(gguf::GGMLType dtype) {
    switch (dtype) {
        case gguf::GGMLType::F32: return "F32";
        case gguf::GGMLType::F16: return "F16";
        case gguf::GGMLType::Q4_0: return "Q4_0";
        case gguf::GGMLType::Q4_1: return "Q4_1";
        case gguf::GGMLType::Q5_0: return "Q5_0";
        case gguf::GGMLType::Q5_1: return "Q5_1";
        case gguf::GGMLType::Q8_0: return "Q8_0";
        case gguf::GGMLType::Q8_1: return "Q8_1";
        case gguf::GGMLType::Q2_K: return "Q2_K";
        case gguf::GGMLType::Q3_K: return "Q3_K";
        case gguf::GGMLType::Q4_K: return "Q4_K";
        case gguf::GGMLType::Q5_K: return "Q5_K";
        case gguf::GGMLType::Q6_K: return "Q6_K";
        case gguf::GGMLType::I8: return "I8";
        case gguf::GGMLType::I16: return "I16";
        case gguf::GGMLType::I32: return "I32";
        case gguf::GGMLType::I64: return "I64";
        case gguf::GGMLType::F64: return "F64";
        case gguf::GGMLType::BF16: return "BF16";
        default: return "UNKNOWN";
    }
}

std::string AllowedDtypesToString(std::initializer_list<gguf::GGMLType> allowed) {
    std::ostringstream oss;
    bool first = true;
    for (const auto dtype : allowed) {
        if (!first) oss << "/";
        first = false;
        oss << DtypeName(dtype);
    }
    return oss.str();
}

struct TensorStorageLayout {
    size_t block_size = 1;
    size_t type_size = 4;
};

TensorStorageLayout StorageLayoutFor(gguf::GGMLType dtype) {
    switch (dtype) {
        case gguf::GGMLType::F32: return {1, 4};
        case gguf::GGMLType::F16: return {1, 2};
        case gguf::GGMLType::Q4_0: return {32, 18};
        case gguf::GGMLType::Q4_1: return {32, 20};
        case gguf::GGMLType::Q5_0: return {32, 22};
        case gguf::GGMLType::Q5_1: return {32, 24};
        case gguf::GGMLType::Q8_0: return {32, 34};
        case gguf::GGMLType::Q8_1: return {32, 40};
        case gguf::GGMLType::Q2_K: return {256, 84};
        case gguf::GGMLType::Q3_K: return {256, 110};
        case gguf::GGMLType::Q4_K: return {256, 144};
        case gguf::GGMLType::Q5_K: return {256, 176};
        case gguf::GGMLType::Q6_K: return {256, 210};
        case gguf::GGMLType::I8: return {1, 1};
        case gguf::GGMLType::I16: return {1, 2};
        case gguf::GGMLType::I32: return {1, 4};
        case gguf::GGMLType::I64: return {1, 8};
        case gguf::GGMLType::F64: return {1, 8};
        default:
            Fail("No byte-size rule for dtype " + DtypeName(dtype));
    }
}

size_t ExpectedByteSize(const std::vector<uint64_t>& dims, gguf::GGMLType dtype) {
    size_t elements = 1;
    for (const uint64_t dim : dims) {
        if (dim == 0) return 0;
        if (dim > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
            elements > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
            Fail("Tensor element count overflow in test byte-size derivation");
        }
        elements *= static_cast<size_t>(dim);
    }

    const auto layout = StorageLayoutFor(dtype);
    const size_t blocks = (elements + layout.block_size - 1) / layout.block_size;
    if (blocks > std::numeric_limits<size_t>::max() / layout.type_size) {
        Fail("Tensor byte count overflow in test byte-size derivation");
    }
    return blocks * layout.type_size;
}

void ExpectAllWeightByteSizes(const gguf::WeightLoader& loader) {
    for (const auto& kv : loader.GetWeightInfos()) {
        const auto& info = kv.second;
        const size_t expected = ExpectedByteSize(info.dimensions, info.dtype);
        if (info.size != expected) {
            std::ostringstream oss;
            oss << info.name << " byte size expected " << expected
                << " but got " << info.size;
            Fail(oss.str());
        }
        if (info.offset % 32 != 0) {
            Fail(info.name + " tensor-data offset is not 32-byte aligned");
        }
    }
}

void ExpectTensor(
    const gguf::WeightLoader& loader,
    const std::string& name,
    std::initializer_list<uint64_t> dims,
    std::initializer_list<gguf::GGMLType> allowed_dtypes) {
    Expect(loader.HasWeight(name), "Missing required tensor: " + name);
    const auto& info = loader.GetWeightInfo(name);
    const std::vector<uint64_t> expected_dims(dims);
    if (info.dimensions != expected_dims) {
        Fail(name + " dimensions expected " + DimsToString(expected_dims) +
             " but got " + DimsToString(info.dimensions));
    }
    if (std::find(allowed_dtypes.begin(), allowed_dtypes.end(), info.dtype) ==
        allowed_dtypes.end()) {
        Fail(name + " dtype expected " + AllowedDtypesToString(allowed_dtypes) +
             " but got " + DtypeName(info.dtype));
    }
    const size_t expected_size = ExpectedByteSize(info.dimensions, info.dtype);
    ExpectEq(name + " byte size", info.size, expected_size);
}

void ExpectLoadedSize(gguf::WeightLoader& loader, const std::string& name) {
    const auto& info = loader.GetWeightInfo(name);
    auto weight = loader.LoadWeight(name, false);
    Expect(weight != nullptr, "Failed to load tensor: " + name);
    ExpectEq(name + " loaded byte count", weight->data.size(), info.size);
}

void TestTargetGGUFTensorLayout(gguf::WeightLoader& loader) {
    const auto& cfg = loader.GetModelConfig();
    ExpectEq("hidden size", cfg.hidden_size, 2048);
    ExpectEq("layer count", cfg.num_layers, 24);
    ExpectEq("attention head count", cfg.num_heads, 8);
    ExpectEq("KV head count", cfg.num_kv_heads, 2);
    ExpectEq("head dimension", cfg.head_dim, 256);
    ExpectEq("intermediate size", cfg.intermediate_size, 6144);
    ExpectEq("context length", cfg.max_position_embeddings, 262144);
    ExpectEq("vocabulary size", cfg.vocab_size, 248320);
    ExpectEq("tensor count", loader.GetWeightInfos().size(), size_t{320});

    ExpectAllWeightByteSizes(loader);

    std::unordered_set<std::string> expected_names;
    auto expect_tensor = [&](const std::string& name,
                             std::initializer_list<uint64_t> dims,
                             std::initializer_list<gguf::GGMLType> dtypes) {
        expected_names.insert(name);
        ExpectTensor(loader, name, dims, dtypes);
    };

    expect_tensor("token_embd.weight", {2048, 248320}, {gguf::GGMLType::Q6_K});
    expect_tensor("output_norm.weight", {2048}, {gguf::GGMLType::F32});

    for (int layer = 0; layer < 24; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";

        expect_tensor(prefix + "attn_norm.weight", {2048}, {gguf::GGMLType::F32});
        expect_tensor(prefix + "post_attention_norm.weight", {2048}, {gguf::GGMLType::F32});
        expect_tensor(prefix + "ffn_gate.weight", {2048, 6144}, {gguf::GGMLType::Q4_K});
        expect_tensor(prefix + "ffn_up.weight", {2048, 6144}, {gguf::GGMLType::Q4_K});
        expect_tensor(
            prefix + "ffn_down.weight",
            {6144, 2048},
            {gguf::GGMLType::Q4_K, gguf::GGMLType::Q6_K});

        if (layer % 4 == 3) {
            expect_tensor(prefix + "attn_q.weight", {2048, 4096}, {gguf::GGMLType::Q4_K});
            expect_tensor(prefix + "attn_k.weight", {2048, 512}, {gguf::GGMLType::Q4_K});
            expect_tensor(
                prefix + "attn_v.weight",
                {2048, 512},
                {gguf::GGMLType::Q4_K, gguf::GGMLType::Q6_K});
            expect_tensor(prefix + "attn_output.weight", {2048, 2048}, {gguf::GGMLType::Q4_K});
            expect_tensor(prefix + "attn_q_norm.weight", {256}, {gguf::GGMLType::F32});
            expect_tensor(prefix + "attn_k_norm.weight", {256}, {gguf::GGMLType::F32});
        } else {
            expect_tensor(prefix + "attn_gate.weight", {2048, 2048}, {gguf::GGMLType::Q4_K});
            expect_tensor(prefix + "attn_qkv.weight", {2048, 6144}, {gguf::GGMLType::Q5_K});
            expect_tensor(prefix + "ssm_alpha.weight", {2048, 16}, {gguf::GGMLType::Q8_0});
            expect_tensor(prefix + "ssm_beta.weight", {2048, 16}, {gguf::GGMLType::Q8_0});
            expect_tensor(prefix + "ssm_conv1d.weight", {4, 6144}, {gguf::GGMLType::F32});
            expect_tensor(prefix + "ssm_dt.bias", {16}, {gguf::GGMLType::F32});
            expect_tensor(prefix + "ssm_a", {16}, {gguf::GGMLType::F32});
            expect_tensor(prefix + "ssm_norm.weight", {128}, {gguf::GGMLType::F32});
            expect_tensor(prefix + "ssm_out.weight", {2048, 2048}, {gguf::GGMLType::Q5_K});
        }
    }

    ExpectEq("expected tensor-name count", expected_names.size(), loader.GetWeightInfos().size());
    for (const auto& kv : loader.GetWeightInfos()) {
        if (expected_names.find(kv.first) == expected_names.end()) {
            Fail("Unexpected tensor in target GGUF layout: " + kv.first);
        }
    }

    ExpectLoadedSize(loader, "output_norm.weight");
    ExpectLoadedSize(loader, "blk.0.attn_gate.weight");
    ExpectLoadedSize(loader, "blk.0.ssm_conv1d.weight");
    ExpectLoadedSize(loader, "blk.3.attn_q.weight");
    ExpectLoadedSize(loader, "blk.23.attn_v.weight");

    std::cout << "Target GGUF tensor layout validated: "
              << loader.GetWeightInfos().size() << " tensors" << std::endl;
}

void TestTargetTokenizer(const std::string& model_path) {
    gguf::GGUFReader reader(model_path);
    Expect(reader.Open(), "Failed to open model for tokenizer validation: " + model_path);
    Expect(reader.ReadHeader(), "Failed to read GGUF header for tokenizer validation");
    Expect(reader.ReadMetadata(), "Failed to read GGUF metadata for tokenizer validation");

    Expect(reader.HasMetadata("tokenizer.ggml.pre"), "Missing tokenizer.ggml.pre");
    Expect(
        reader.GetMetadata("tokenizer.ggml.pre").AsString() == "qwen35",
        "Target tokenizer pre-tokenizer must be qwen35");

    QwenTokenizer tokenizer;
    Expect(tokenizer.LoadFromGGUF(reader), "Failed to load Qwen tokenizer metadata");
    ExpectEq("target tokenizer EOS id", tokenizer.EosTokenID(), 248046);
    ExpectEq("target tokenizer padding id", tokenizer.PadTokenID(), 248055);

    const std::string chat_prefix = "<|im_start|>user\nhi<|im_end|>\n";
    const auto chat_ids = tokenizer.Encode(chat_prefix);
    Expect(!chat_ids.empty(), "Tokenizer produced no ids for chat prefix");
    ExpectEq("im_start token id", chat_ids.front(), 248045);
    Expect(
        std::find(chat_ids.begin(), chat_ids.end(), 248046) != chat_ids.end(),
        "Tokenizer did not preserve <|im_end|> as a special token");

    const auto tool_ids = tokenizer.Encode("<tool_call>x</tool_call><think></think>");
    Expect(tool_ids.size() >= 5, "Tokenizer produced too few ids for tool special tokens");
    ExpectEq("tool_call token id", tool_ids.front(), 248058);
    Expect(
        std::find(tool_ids.begin(), tool_ids.end(), 248059) != tool_ids.end(),
        "Tokenizer did not preserve </tool_call> as a special token");
    Expect(
        std::find(tool_ids.begin(), tool_ids.end(), 248068) != tool_ids.end(),
        "Tokenizer did not preserve <think> as a special token");
    Expect(
        std::find(tool_ids.begin(), tool_ids.end(), 248069) != tool_ids.end(),
        "Tokenizer did not preserve </think> as a special token");

    const std::string mixed =
        std::string("DCA: cafe\xCC\x81\n") + "\xE4\xB8\xAD\xE6\x96\x87 123!";
    const auto mixed_ids = tokenizer.Encode(mixed);
    const std::string decoded = tokenizer.Decode(mixed_ids);
    Expect(decoded == mixed, "Qwen35 tokenizer byte-level round trip failed");

    std::cout << "Target Qwen35 tokenizer validated: specials and regex path" << std::endl;
}

int HexValue(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return 10 + ch - 'a';
    if (ch >= 'A' && ch <= 'F') return 10 + ch - 'A';
    return -1;
}

std::string DecodeHexBytes(const std::string& hex) {
    if (hex.size() % 2 != 0) Fail("tokenizer golden hex prompt has odd length");
    std::string out;
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
        const int hi = HexValue(hex[i]);
        const int lo = HexValue(hex[i + 1]);
        if (hi < 0 || lo < 0) Fail("tokenizer golden prompt has invalid hex");
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return out;
}

std::vector<int> ParseIdList(const std::string& ids) {
    std::vector<int> out;
    size_t offset = 0;
    while (offset < ids.size()) {
        const size_t comma = ids.find(',', offset);
        const std::string item = ids.substr(
            offset,
            comma == std::string::npos ? std::string::npos : comma - offset);
        if (!item.empty()) out.push_back(std::stoi(item));
        if (comma == std::string::npos) break;
        offset = comma + 1;
    }
    return out;
}

void TestTokenizerGoldenFileIfAvailable(const std::string& model_path) {
    const char* golden_env = std::getenv("DCA_TOKENIZER_GOLDEN");
    if (!golden_env) {
        std::cout << "DCA_TOKENIZER_GOLDEN not set; skipping external tokenizer parity"
                  << std::endl;
        return;
    }

    gguf::GGUFReader reader(model_path);
    Expect(reader.Open(), "Failed to open model for tokenizer golden test");
    Expect(reader.ReadHeader(), "Failed to read tokenizer golden GGUF header");
    Expect(reader.ReadMetadata(), "Failed to read tokenizer golden GGUF metadata");
    QwenTokenizer tokenizer;
    Expect(tokenizer.LoadFromGGUF(reader), "Failed to load tokenizer for golden test");

    std::ifstream input(golden_env);
    Expect(input.is_open(), std::string("Failed to open tokenizer golden file: ") + golden_env);

    size_t checked = 0;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        Expect(tab != std::string::npos, "tokenizer golden line must be hex<TAB>ids");
        const std::string prompt = DecodeHexBytes(line.substr(0, tab));
        const std::vector<int> expected = ParseIdList(line.substr(tab + 1));
        ExpectIds("external tokenizer golden case " + std::to_string(checked),
                  tokenizer.Encode(prompt),
                  expected);
        ++checked;
    }
    Expect(checked > 0, "tokenizer golden file had no test cases");
    std::cout << "External tokenizer parity validated: " << checked << " cases" << std::endl;
}

void TestSyntheticGGUFFixture() {
    const std::string path = WriteSyntheticGGUFFixture();

    gguf::GGUFReader reader(path);
    Expect(reader.Open(), "failed to open synthetic GGUF fixture");
    Expect(reader.ReadHeader(), "failed to read synthetic GGUF header");
    Expect(reader.ReadMetadata(), "failed to read synthetic GGUF metadata");
    Expect(reader.ReadTensorInfos(), "failed to read synthetic GGUF tensor infos");
    Expect(reader.Validate(), "synthetic GGUF did not validate");
    ExpectEq("synthetic tensor count", reader.GetHeader().tensor_count, uint64_t{3});
    ExpectEq("synthetic alignment", reader.GetAlignment(), uint64_t{32});
    ExpectEq("synthetic tensor-data alignment", reader.GetTensorDataOffset() % 32, uint64_t{0});

    const auto cfg = reader.GetQwenConfig();
    ExpectEq("synthetic hidden size", cfg.hidden_size, 4);
    ExpectEq("synthetic layer count", cfg.num_layers, 1);
    ExpectEq("synthetic head count", cfg.num_heads, 1);
    ExpectEq("synthetic KV head count", cfg.num_kv_heads, 1);
    ExpectEq("synthetic head dim", cfg.head_dim, 4);
    ExpectEq("synthetic vocab size", cfg.vocab_size, 266);

    QwenTokenizer tokenizer;
    Expect(tokenizer.LoadFromGGUF(reader), "failed to load synthetic tokenizer");
    ExpectEq("synthetic eos", tokenizer.EosTokenID(), 263);
    ExpectEq("synthetic pad", tokenizer.PadTokenID(), 0);
    ExpectIds("synthetic DCA merge", tokenizer.Encode("DCA"), {257});
    ExpectIds("synthetic hello merge", tokenizer.Encode("hello"), {261});
    ExpectIds("synthetic specials",
              tokenizer.Encode("<think>DCA</think>"),
              {264, 257, 265});
    const std::string cjk = "\xE4\xB8\xAD\xE6\x96\x87";
    ExpectIds("synthetic CJK bytes", tokenizer.Encode(cjk), ByteIds(cjk));
    const std::string combining = "cafe\xCC\x81";
    ExpectIds("synthetic combining mark bytes",
              tokenizer.Encode(combining),
              ByteIds(combining));
    Expect(tokenizer.Decode(tokenizer.Encode(cjk + combining)) == cjk + combining,
           "synthetic tokenizer round trip failed");

    gguf::WeightLoader loader;
    Expect(loader.Open(path), "failed to open synthetic fixture through WeightLoader");
    ExpectEq("synthetic weight count", loader.GetWeightInfos().size(), size_t{3});
    ExpectAllWeightByteSizes(loader);
    ExpectTensor(loader, "token_embd.weight", {4, 266}, {gguf::GGMLType::I8});
    ExpectTensor(loader, "output_norm.weight", {4}, {gguf::GGMLType::F32});
    ExpectTensor(loader, "blk.0.attn_gate.weight", {256, 1}, {gguf::GGMLType::Q4_K});
    ExpectLoadedSize(loader, "token_embd.weight");
    ExpectLoadedSize(loader, "output_norm.weight");
    ExpectLoadedSize(loader, "blk.0.attn_gate.weight");

    const auto norm = loader.LoadWeight("output_norm.weight", false);
    const auto norm_q16 = gguf::WeightToQ16(*norm);
    ExpectEq("synthetic norm q16 count", norm_q16.size(), size_t{4});
    ExpectEq("synthetic norm q16 value", norm_q16[0], 65536);

    const auto gate = loader.LoadWeight("blk.0.attn_gate.weight", false);
    const std::vector<int8_t> ones(256, 1);
    const auto projected = gguf::MatVecKQuantInt8Q16(*gate, ones);
    ExpectEq("synthetic q4 projection count", projected.size(), size_t{1});
    ExpectEq("synthetic q4 projection value", projected[0], 256LL << 16);

    model::Qwen3_5::Config model_cfg;
    model_cfg.model_path = path;
    model::Qwen3_5 model(model_cfg);
    Expect(model.Load(), "synthetic model metadata load failed");
    model::Qwen3_5::GenerationConfig gen;
    gen.max_tokens = 3;
    gen.echo = false;
    gen.dca_layered_single_token = false;
    gen.dca_head_only = false;
    std::vector<std::string> stream_chunks;
    gen.stream_callback = [&](const std::string& piece) {
        stream_chunks.push_back(piece);
    };
    const auto result = model.Generate("stream", gen);
    std::string streamed;
    for (const auto& chunk : stream_chunks) streamed += chunk;
    ExpectEq("synthetic stream chunk count", stream_chunks.size(),
             static_cast<size_t>(result.num_tokens));
    Expect(streamed == result.text, "synthetic token streaming did not match result text");

    model::Qwen3_5::GenerationConfig session_gen;
    session_gen.max_tokens = 2;
    session_gen.dca_layered_single_token = false;
    session_gen.dca_head_only = false;
    auto session = model.CreateSession();
    const auto first = model.GenerateWithSession(session, "hello", session_gen);
    const auto first_stats = model.GetSessionStats(session);
    ExpectEq("first session reused prefix", first_stats.reused_prefix_tokens, int64_t{0});
    Expect(first_stats.last_prompt_tokens_evaluated > 0,
           "first session should evaluate prompt tokens");
    const auto second = model.GenerateWithSession(session, "DCA", session_gen);
    const auto second_stats = model.GetSessionStats(session);
    Expect(second_stats.reused_prefix_tokens > first_stats.tokens_in_state / 2,
           "second session should reuse prior prefix tokens");
    Expect(second_stats.last_prompt_tokens_evaluated > 0,
           "second session should evaluate new prompt delta");

    const std::string replay_prompt = "hello" + first.text + "DCA";
    const auto cold_second = model.Generate(replay_prompt, session_gen);
    Expect(second.text == cold_second.text,
           "session reuse deterministic output did not match cold replay");

    std::cout << "Synthetic GGUF fixture validated: parser, tokenizer, weights, streaming, session reuse"
              << std::endl;
}

} // namespace

void TestIntegerMatMul() {
    tensor::IntegerMatrix::Config cfg;
    cfg.rows = 4;
    cfg.cols = 4;
    cfg.format = tensor::MatrixFormat::INT8;

    tensor::IntegerMatrix A(cfg), B(cfg);
    for (int64_t i = 0; i < 16; ++i) {
        A.Set<int8_t>(i / 4, i % 4, static_cast<int8_t>(i));
        B.Set<int8_t>(i / 4, i % 4, static_cast<int8_t>(16 - i));
    }

    tensor::MatMulConfig matmul_cfg;
    matmul_cfg.use_simd = false;
    tensor::IntegerMatMul matmul(matmul_cfg);
    auto C = matmul.Multiply(A, B);

    std::cout << "MatMul C[0,0]: " << C->Get<int32_t>(0, 0) << std::endl;
}

void TestGGUFMetadataIfAvailable() {
    const char* model_env = std::getenv("DCA_TEST_MODEL");
    if (!model_env) {
        std::cout << "DCA_TEST_MODEL not set; skipping GGUF smoke test" << std::endl;
        return;
    }

    gguf::WeightLoader loader;
    if (!loader.Open(model_env)) {
        std::cout << "Failed to open model: " << model_env << std::endl;
        return;
    }

    const auto& cfg = loader.GetModelConfig();
    std::cout << "GGUF hidden size: " << cfg.hidden_size << std::endl;
    std::cout << "GGUF layers: " << cfg.num_layers << std::endl;
    std::cout << "GGUF tensors: " << loader.GetWeightInfos().size() << std::endl;

    TestTargetGGUFTensorLayout(loader);
    TestTargetTokenizer(model_env);
    TestTokenizerGoldenFileIfAvailable(model_env);

    auto check_dequant = [&](const std::string& name) {
        if (!loader.HasWeight(name)) {
            std::cout << "Missing optional tensor: " << name << std::endl;
            return;
        }
        const auto& info = loader.GetWeightInfo(name);
        auto weight = loader.LoadWeight(name, true);
        std::cout << "Loaded " << name << " [";
        for (size_t i = 0; i < info.dimensions.size(); ++i) {
            if (i > 0) std::cout << "x";
            std::cout << info.dimensions[i];
        }
        std::cout << "] type " << static_cast<int>(info.dtype) << ": "
                  << weight->dequantized_i8.size() << " dequantized values" << std::endl;
    };

    check_dequant("output_norm.weight");
    check_dequant("blk.0.attn_gate.weight");
    check_dequant("blk.0.attn_qkv.weight");
    check_dequant("blk.0.ffn_down.weight");

    auto gate = loader.LoadWeight("blk.0.attn_gate.weight", false);
    std::vector<int8_t> activation(static_cast<size_t>(cfg.hidden_size), 1);
    auto projected = gguf::MatVecKQuantInt8Q16(*gate, activation, 4);
    std::cout << "Direct Q4_K matvec outputs: " << projected.size()
              << " first_q16=" << (projected.empty() ? 0 : projected.front()) << std::endl;

    std::vector<int16_t> activation_q8_8(static_cast<size_t>(cfg.hidden_size), 256);
    auto projected_q8_8 = gguf::ProjectKQuantQ8_8ToQ16(*gate, activation_q8_8, 4);
    std::cout << "Q8.8->Q4_K projection outputs: " << projected_q8_8.size()
              << " first_q16="
              << (projected_q8_8.empty() ? 0 : projected_q8_8.front()) << std::endl;

    auto attn_norm = loader.LoadWeight("blk.0.attn_norm.weight", false);
    auto attn_norm_q16 = gguf::WeightToQ16(*attn_norm);
    auto norm_projection = transformer::RunDcaNormProjection(
        activation_q8_8,
        attn_norm_q16,
        *gate,
        4);
    std::cout << "DCA norm+Q4_K projection outputs: "
              << norm_projection.projection_q16.size()
              << " first_q16="
              << (norm_projection.projection_q16.empty()
                      ? 0
                      : norm_projection.projection_q16.front())
              << " saturated="
              << (norm_projection.trace.normalized_saturated_to_q8_8 ? "yes" : "no")
              << std::endl;
}

void TestModelSmokeIfAvailable() {
    const char* model_env = std::getenv("DCA_TEST_MODEL");
    if (!model_env) {
        std::cout << "DCA_TEST_MODEL not set; skipping model smoke test" << std::endl;
        return;
    }

    model::Qwen3_5::Config cfg;
    cfg.model_path = model_env;
    model::Qwen3_5 model(cfg);
    if (!model.Load()) {
        std::cout << "Model load failed" << std::endl;
        return;
    }

    model::Qwen3_5::GenerationConfig gen;
    gen.max_tokens = 2;
    gen.echo = true;
    auto result = model.Generate("DCA", gen);
    if (result.num_tokens < 1 || result.num_tokens > gen.max_tokens) {
        throw std::runtime_error("Layered DCA smoke token count out of range");
    }
    if (result.text.rfind("DCA", 0) != 0) {
        throw std::runtime_error("Layered DCA smoke should echo the prompt prefix");
    }
    std::cout << "Smoke text: " << result.text << std::endl;
    std::cout << "Smoke tokens: " << result.num_tokens << std::endl;
}

int main() {
    try {
        std::cout << "DCA Transformer End-to-End Smoke Test" << std::endl;
        TestIntegerMatMul();
        TestSyntheticGGUFFixture();
        TestGGUFMetadataIfAvailable();
        TestModelSmokeIfAvailable();
        std::cout << "Done" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return 1;
    }
}
