/**
 * DCA Transformer 简单测试程序
 *
 * 测试核心组件的功能
 */

#include "../src/dca_core/dca_ops.hpp"
#include "../src/gguf_reader/k_quant.hpp"
#include "../src/gguf_reader/weight_loader.hpp"
#include "../src/sampling/dca_sampler.hpp"
#include "../src/transformer/dca_layer.hpp"
#include "../src/transformer/dca_norm.hpp"
#include "../src/transformer/discrete_softmax.hpp"
#include "../src/transformer/kv_cache.hpp"
#include "../src/tokenizer/qwen_vocab.hpp"
#include <iostream>
#include <vector>
#include <chrono>
#include <array>
#include <cstring>
#include <stdexcept>

using namespace dca;

void WriteHalf(std::vector<uint8_t>& block, size_t offset, uint16_t value) {
    std::memcpy(block.data() + offset, &value, sizeof(value));
}

void FillKScaleOnes(std::vector<uint8_t>& block, size_t offset) {
    static const uint8_t scales[12] = {1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};
    std::memcpy(block.data() + offset, scales, sizeof(scales));
}

void TestKQuantDots() {
    std::cout << "\n=== Testing K-Quant DCA Dots ===" << std::endl;

    std::array<int8_t, gguf::kquant::QK_K> ones{};
    ones.fill(1);

    std::vector<uint8_t> q4(gguf::kquant::Q4_K_BLOCK_SIZE, 0);
    WriteHalf(q4, 0, 0x3C00);
    WriteHalf(q4, 2, 0);
    FillKScaleOnes(q4, 4);
    std::fill(q4.begin() + 16, q4.end(), static_cast<uint8_t>(0x11));

    std::vector<uint8_t> q5(gguf::kquant::Q5_K_BLOCK_SIZE, 0);
    WriteHalf(q5, 0, 0x3C00);
    WriteHalf(q5, 2, 0);
    FillKScaleOnes(q5, 4);
    std::fill(q5.begin() + 48, q5.end(), static_cast<uint8_t>(0x11));

    std::vector<uint8_t> q6(gguf::kquant::Q6_K_BLOCK_SIZE, 0);
    std::fill(q6.begin(), q6.begin() + 128, static_cast<uint8_t>(0x11));
    std::fill(q6.begin() + 128, q6.begin() + 192, static_cast<uint8_t>(0xAA));
    std::fill(q6.begin() + 192, q6.begin() + 208, static_cast<uint8_t>(1));
    WriteHalf(q6, 208, 0x3C00);

    const int64_t expected = static_cast<int64_t>(gguf::kquant::QK_K) << 16;
    const int64_t q4_dot = gguf::kquant::DotQ4KInt8Q16(q4.data(), ones.data());
    const int64_t q5_dot = gguf::kquant::DotQ5KInt8Q16(q5.data(), ones.data());
    const int64_t q6_dot = gguf::kquant::DotQ6KInt8Q16(q6.data(), ones.data());

    if (q4_dot != expected || q5_dot != expected || q6_dot != expected) {
        throw std::runtime_error("K-quant dot product invariant failed");
    }

    std::cout << "Q4/Q5/Q6 dot Q16: " << q4_dot << std::endl;

    auto check_matvec = [&](const std::vector<uint8_t>& block,
                            gguf::GGMLType dtype,
                            const char* name) {
        gguf::LoadedWeight weight;
        weight.info.name = name;
        weight.info.dtype = dtype;
        weight.info.dimensions = {gguf::kquant::QK_K, 1};
        weight.data = block;
        const auto y = gguf::MatVecKQuantInt8Q16(
            weight,
            std::vector<int8_t>(ones.begin(), ones.end()));
        if (y.size() != 1 || y[0] != expected) {
            throw std::runtime_error(std::string(name) + " matvec invariant failed");
        }

        const std::vector<int16_t> q8_8_ones(gguf::kquant::QK_K, 256);
        const auto projected = gguf::ProjectKQuantQ8_8ToQ16(weight, q8_8_ones);
        if (projected.size() != 1 || projected[0] != expected) {
            throw std::runtime_error(std::string(name) + " Q8.8 projection failed");
        }
    };

    check_matvec(q4, gguf::GGMLType::Q4_K, "q4_k");
    check_matvec(q5, gguf::GGMLType::Q5_K, "q5_k");
    check_matvec(q6, gguf::GGMLType::Q6_K, "q6_k");

    gguf::LoadedWeight projection;
    projection.info.name = "synthetic.q4_k";
    projection.info.dtype = gguf::GGMLType::Q4_K;
    projection.info.dimensions = {gguf::kquant::QK_K, 1};
    projection.data = q4;
    const std::vector<int16_t> input_q8_8(gguf::kquant::QK_K, 256);
    const std::vector<int32_t> norm_weight_q16(gguf::kquant::QK_K, 65536);
    const auto norm_projection = transformer::RunDcaNormProjection(
        input_q8_8,
        norm_weight_q16,
        projection);
    if (norm_projection.projection_q16.size() != 1 ||
        norm_projection.projection_q16[0] != expected ||
        norm_projection.trace.normalized_saturated_to_q8_8) {
        throw std::runtime_error("DCA norm+projection invariant failed");
    }
}

void TestDcaRMSNorm() {
    std::cout << "\n=== Testing DCA RMSNorm ===" << std::endl;

    const std::vector<int16_t> input = {256, 256, 256, 256};
    const std::vector<int32_t> weight(input.size(), 65536);
    const auto normalized = transformer::RMSNormQ8_8ToQ16(input, weight, 0);
    for (int64_t value : normalized) {
        if (value != 65536) {
            throw std::runtime_error("RMSNorm unit invariant failed");
        }
    }

    const auto q8_8 = transformer::SaturateQ16ToQ8_8(normalized);
    for (int16_t value : q8_8) {
        if (value != 256) {
            throw std::runtime_error("RMSNorm Q16->Q8.8 conversion failed");
        }
    }

    std::cout << "RMSNorm Q16[0]: " << normalized[0] << std::endl;
}

void TestBPETokenizerRoundTrip() {
    std::cout << "\n=== Testing BPE Tokenizer Round Trip ===" << std::endl;

    BPETokenizer tokenizer;
    const std::string text = "DCA world\n";
    const auto ids = tokenizer.Encode(text);
    const auto decoded = tokenizer.Decode(ids);
    if (decoded != text) {
        throw std::runtime_error("BPE byte-unicode round trip failed");
    }

    std::cout << "BPE tokens: " << ids.size() << std::endl;
}

void TestDcaIntegerSampler() {
    std::cout << "\n=== Testing DCA Integer Sampler ===" << std::endl;

    const std::vector<int64_t> logits = {
        10LL << 16,
        20LL << 16,
        15LL << 16,
        5LL << 16,
    };
    const std::vector<int> history = {1, 2, 3};

    sampling::DcaSamplingConfig greedy;
    greedy.temperature_q16 = 0;
    greedy.top_k = 1;
    auto greedy_result = sampling::SampleLogitsQ16(logits, greedy, history, 0);
    if (greedy_result.token_id != 1 || !greedy_result.greedy) {
        throw std::runtime_error("DCA greedy sampler invariant failed");
    }

    sampling::DcaSamplingConfig sampled;
    sampled.temperature_q16 = 65536;
    sampled.top_k = 2;
    sampled.top_p_q16 = 65536;
    sampled.seed = 1234;
    auto sampled_result = sampling::SampleLogitsQ16(logits, sampled, history, 0);
    if (sampled_result.candidate_count != 2 ||
        (sampled_result.token_id != 1 && sampled_result.token_id != 2) ||
        sampled_result.probability_q16 <= 0) {
        throw std::runtime_error("DCA top-k sampler invariant failed");
    }

    sampled.top_p_q16 = 1;
    auto top_p_result = sampling::SampleLogitsQ16(logits, sampled, history, 0);
    if (top_p_result.candidate_count != 1 || top_p_result.token_id != 1) {
        throw std::runtime_error("DCA top-p cutoff invariant failed");
    }

    std::cout << "Sampler token: " << sampled_result.token_id
              << " probability_q16=" << sampled_result.probability_q16 << std::endl;
}

/**
 * @brief 测试离散Softmax
 */
void TestDiscreteSoftmax() {
    std::cout << "=== Testing DiscreteSoftmax ===" << std::endl;

    transformer::DiscreteSoftmax::Config config;
    transformer::DiscreteSoftmax softmax(config);

    // 测试1：正常范围的logits
    std::vector<int32_t> logits1 = {0, 256, 512, -256, -512};
    auto probs1 = softmax.Compute(logits1);

    std::cout << "Test 1 - Normal range logits:" << std::endl;
    std::cout << "Input: ";
    for (auto logit : logits1) {
        std::cout << logit << " ";
    }
    std::cout << std::endl;

    std::cout << "Output (Q0.16 format): ";
    int32_t sum = 0;
    for (auto prob : probs1) {
        std::cout << prob << " ";
        sum += prob;
    }
    std::cout << std::endl;
    std::cout << "Sum: " << sum << " (expected: " << 65536 << ")" << std::endl;

    // 测试2：大范围logits
    std::vector<int32_t> logits2 = {0, 1024, 2048, -1024, -2048};
    auto probs2 = softmax.Compute(logits2);

    std::cout << "Test 2 - Large range logits:" << std::endl;
    std::cout << "Output (Q0.16 format): ";
    sum = 0;
    for (auto prob : probs2) {
        std::cout << prob << " ";
        sum += prob;
    }
    std::cout << std::endl;
    std::cout << "Sum: " << sum << " (expected: " << 65536 << ")" << std::endl;

    // 获取统计信息
    auto stats = softmax.GetStats();
    std::cout << "Statistics:" << std::endl;
    std::cout << "  Lookup count: " << stats.lookup_count << std::endl;
    std::cout << "  Underflow count: " << stats.underflow_count << std::endl;
    std::cout << "  TopK count: " << stats.topk_count << std::endl;
    std::cout << "  Lookup rate: " << stats.lookup_rate << std::endl;
}

/**
 * @brief 测试RoPE
 */
void TestRoPE() {
    return;
#if 0

    const int64_t head_dim = 64;
    const double theta = 10000.0;

    transformer::RoPE rope(head_dim, theta);

    // 创建query和key
    std::vector<core::Int16_16> q(head_dim), k(head_dim);
    for (int64_t i = 0; i < head_dim; ++i) {
        q[static_cast<size_t>(i)].value = static_cast<int32_t>(1000 + i * 100);
        k[static_cast<size_t>(i)].value = static_cast<int32_t>(2000 + i * 100);
    }

    // 应用RoPE
    rope.Apply(5, q, k);

    std::cout << "Applied RoPE at position 5" << std::endl;
    std::cout << "Q[0]: " << q[0].value << std::endl;
    std::cout << "K[0]: " << k[0].value << std::endl;
#endif
}

/**
 * @brief 测试KV Cache
 */
void TestKVCache() {
    std::cout << "\n=== Testing KVCache ===" << std::endl;

    transformer::KVCache::Config config;
    config.num_layers = 2;
    config.num_kv_heads = 2;
    config.head_dim = 64;
    config.max_seq_len = 100;
    config.use_quantization = false;

    transformer::KVCache cache(config);

    // 添加一些key和value
    std::vector<int8_t> keys(64), values(64);
    for (int i = 0; i < 64; ++i) {
        keys[i] = static_cast<int8_t>(i);
        values[i] = static_cast<int8_t>(100 + i);
    }

    cache.Update(0, 0, keys, values);

    std::cout << "Added KV to layer 0, head 0" << std::endl;
    std::cout << "Current sequence length: " << cache.GetSeqLen() << std::endl;
    std::cout << "Memory usage: " << cache.GetMemoryUsage() << " bytes" << std::endl;

    // 获取keys
    const auto& retrieved_keys = cache.GetKeys(0, 0);
    std::cout << "Retrieved keys[0]: " << static_cast<int>(retrieved_keys[0]) << std::endl;
}

/**
 * @brief 性能测试
 */
void TestPerformance() {
    std::cout << "\n=== Performance Test ===" << std::endl;

    transformer::DiscreteSoftmax::Config config;
    transformer::DiscreteSoftmax softmax(config);

    // 创建大批量logits
    const int vocab_size = 32000;
    std::vector<int32_t> logits(vocab_size);
    for (int i = 0; i < vocab_size; ++i) {
        logits[i] = (rand() % 2000) - 1000;
    }

    // 测试Softmax性能
    auto start = std::chrono::high_resolution_clock::now();
    auto probs = softmax.Compute(logits);
    auto end = std::chrono::high_resolution_clock::now();

    double elapsed = std::chrono::duration<double>(end - start).count();
    std::cout << "Softmax on " << vocab_size << " logits: " << elapsed << " seconds" << std::endl;
    std::cout << "Throughput: " << (vocab_size / elapsed) << " logits/sec" << std::endl;
}

/**
 * @brief 主函数
 */
int main() {
    std::cout << "DCA Transformer Component Test" << std::endl;
    std::cout << "================================" << std::endl;

    try {
        TestDiscreteSoftmax();
        TestKVCache();
        TestKQuantDots();
        TestDcaRMSNorm();
        TestBPETokenizerRoundTrip();
        TestDcaIntegerSampler();
        TestPerformance();

        std::cout << "\n=== All tests completed successfully ===" << std::endl;
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
