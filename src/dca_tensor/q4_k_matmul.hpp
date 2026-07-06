/**
 * Q4_K量化矩阵乘法优化实现
 *
 * 基于ggml-quants.c的vec_dot_q4_k实现
 * 支持直接在量化格式上计算，避免全量反量化
 *
 * 参考资源:
 * - https://github.com/ggerganov/llama.cpp/blob/master/ggml/src/ggml-quants.c
 * - https://haroldbenoit.com/notes/ml/llms/quantization/llama.cpp/k-quants-implementation
 */

#pragma once

#include <cstdint>
#include <cstring>
#include <algorithm>

namespace dca {
namespace tensor {

// ==================== Q4_K块结构定义 ====================

/**
 * @brief Q4_K块结构（基于ggml-quants-k.h）
 *
 * 每个super-block包含256个权重，结构如下：
 * - 2个半精度浮点数 (d, d_min) - 主缩放因子和最小值缩放因子
 * - 8个int8缩放因子 (s[0..7]) - 用于8个sub-blocks
 * - 2个16位掩码 (qh) - 高位量化信息
 * - 128字节 (256个4位权重) - 实际的权重数据
 */
struct Q4_K_Block {
    uint16_t d;        // 主缩放因子 (half float)
    uint16_t dmin;     // 最小值缩放因子 (half float)
    int8_t scales[12]; // 缩放因子 (12字节)
    uint16_t qh[2];    // 高位掩码 (4字节)
    uint8_t qs[128];   // 量化权重 (128字节，256个4-bit值)

    // 验证块大小
    static constexpr size_t SIZE = sizeof(Q4_K_Block);
    static_assert(SIZE == 144, "Q4_K block size mismatch");
};

/**
 * @brief Q4_K矩阵乘法配置
 */
struct Q4_K_MatMulConfig {
    bool use_simd = true;
    bool use_threading = false;
    int num_threads = 1;
    int64_t block_size = 256;  // QK_K
};

// ==================== 辅助函数 ====================

/**
 * @brief 半精度浮点数转单精度浮点数
 * IEEE 754 binary16格式
 */
static inline float half_to_float(uint16_t h) {
    const uint32_t sign = (h & 0x8000) << 16;
    const uint32_t exp = (h & 0x7C00) >> 10;
    const uint32_t mant = h & 0x03FF;

    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000 | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }

    float result;
    std::memcpy(&result, &f, sizeof(float));
    return result;
}

/**
 * @brief 从Q4_K块中获取量化值
 */
static inline int8_t get_q4_k_value(const Q4_K_Block& block, int idx) {
    // qs数组存储256个4-bit值
    int byte_idx = idx / 2;
    bool high_nibble = (idx % 2) == 1;

    uint8_t packed = block.qs[byte_idx];
    int8_t val;

    if (high_nibble) {
        val = (packed >> 4) & 0x0F;
    } else {
        val = packed & 0x0F;
    }

    // 转换为有符号整数（4位补码）
    if (val >= 8) {
        val -= 16;
    }

    // 获取对应的缩放因子
    int scale_idx = (idx / 32) % 8;  // 每32个权重使用一个缩放因子

    // 应用缩放因子（简化处理）
    float scale = half_to_float(block.d) * (block.scales[scale_idx] / 127.0f);
    float dmin = half_to_float(block.dmin);

    // 反量化公式: y = s * q - m
    float result = scale * val - dmin;

    return static_cast<int8_t>(std::round(result));
}

/**
 * @brief Q4_K向量点积（简化版）
 *
 * 计算 Q4_K量化的向量和INT8向量的点积
 *
 * @param q4_block Q4_K量化块
 * @param int8_vec INT8向量
 * @param size 向量大小
 * @return 点积结果
 */
static inline int32_t vec_dot_q4_k_int8(
    const Q4_K_Block& q4_block,
    const int8_t* int8_vec,
    int64_t size) {

    int32_t sum = 0;

    for (int64_t i = 0; i < size && i < 256; ++i) {
        int8_t q4_val = get_q4_k_value(q4_block, i);
        sum += static_cast<int32_t>(q4_val) * static_cast<int32_t>(int8_vec[i]);
    }

    return sum;
}

// ==================== SIMD优化版本 ====================

#ifdef __AVX2__
/**
 * @brief Q4_K向量点积 - AVX2优化
 *
 * 使用AVX2指令集加速Q4_K点积计算
 */
static inline int32_t vec_dot_q4_k_int8_avx2(
    const Q4_K_Block& q4_block,
    const int8_t* int8_vec,
    int64_t size) {

    // 加载缩放因子
    float d = half_to_float(q4_block.d);
    float dmin = half_to_float(q4_block.dmin);

    int32_t sum = 0;

    // 处理32字节对齐的部分（256个4-bit值）
    for (int64_t i = 0; i < 128; i += 32) {
        // 加载32字节的Q4_K数据（64个4-bit值）
        __m256i qs_vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&q4_block.qs[i]));

        // 解包4-bit值到8-bit
        __m256i qs_low = _mm256_and_si256(qs_vec, _mm256_set1_epi8(0x0F));
        __m256i qs_high = _mm256_srli_epi16(qs_vec, 4);
        qs_high = _mm256_and_si256(qs_high, _mm256_set1_epi8(0x0F));

        // 转换为有符号整数
        __m256i qs_low_signed = _mm256_sub_epi8(qs_low, _mm256_set1_epi8(8));
        __m256i qs_high_signed = _mm256_sub_epi8(qs_high, _mm256_set1_epi8(8));

        // 加载对应的int8向量
        __m256i int8_low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&int8_vec[i * 2]));
        __m256i int8_high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&int8_vec[i * 2 + 32]));

        // 点积计算
        __m256i prod_low = _mm256_madd_epi16(
            _mm256_unpacklo_epi8(qs_low_signed, _mm256_setzero_si256()),
            _mm256_unpacklo_epi8(int8_low, _mm256_setzero_si256())
        );
        __m256i prod_high = _mm256_madd_epi16(
            _mm256_unpacklo_epi8(qs_high_signed, _mm256_setzero_si256()),
            _mm256_unpacklo_epi8(int8_high, _mm256_setzero_si256())
        );

        // 累加
        __m256i prod = _mm256_add_epi32(prod_low, prod_high);
        __m256i sum_vec = _mm256_hadd_epi32(prod, prod);
        sum_vec = _mm256_hadd_epi32(sum_vec, sum_vec);

        int32_t block_sum = _mm256_extract_epi32(sum_vec, 0) +
                           _mm256_extract_epi32(sum_vec, 4);
        sum += block_sum;
    }

    // 应用缩放因子
    sum = static_cast<int32_t>(sum * d);

    return sum;
}
#endif

#ifdef __ARM_NEON
/**
 * @brief Q4_K向量点积 - ARM NEON优化
 */
static inline int32_t vec_dot_q4_k_int8_neon(
    const Q4_K_Block& q4_block,
    const int8_t* int8_vec,
    int64_t size) {

    float d = half_to_float(q4_block.d);
    float dmin = half_to_float(q4_block.dmin);

    int32_t sum = 0;

    // NEON实现
    for (int64_t i = 0; i < 128; i += 16) {
        // 加载16字节Q4_K数据（32个4-bit值）
        uint8x16_t qs_vec = vld1q_u8(&q4_block.qs[i]);

        // 解包4-bit值
        uint8x8_t qs_low = vget_low_u8(qs_vec);
        uint8x8_t qs_high = vget_high_u8(qs_vec);

        uint8x8_t qs_low_4bit = vand_u8(qs_low, vdup_n_u8(0x0F));
        uint8x8_t qs_high_4bit = vshrn_n_u16(vshll_n_u8(qs_high, 8), 4);

        // 转换为有符号
        int8x8_t qs_low_signed = vreinterpret_s8_u8(vsub_u8(qs_low_4bit, vdup_n_u8(8)));
        int8x8_t qs_high_signed = vreinterpret_s8_u8(vsub_u8(qs_high_4bit, vdup_n_u8(8)));

        // 加载int8向量
        int8x16_t int8_vec16 = vld1q_s8(&int8_vec[i * 2]);
        int8x8_t int8_low = vget_low_s8(int8_vec16);
        int8x8_t int8_high = vget_high_s8(int8_vec16);

        // 点积计算
        int16x8_t prod_low = vmull_s8(qs_low_signed, int8_low);
        int16x8_t prod_high = vmull_s8(qs_high_signed, int8_high);

        // 累加
        int32x4_t sum_vec = vpaddlq_s16(vaddq_s16(vreinterpretq_s16_s64(prod_low),
                                                      vreinterpretq_s16_s64(prod_high)));

        sum += vaddvq_s32(sum_vec);
    }

    // 应用缩放因子
    sum = static_cast<int32_t>(sum * d);

    return sum;
}
#endif

// ==================== Q4_K矩阵乘法类 ====================

/**
 * @brief Q4_K量化矩阵乘法器
 */
class Q4_K_MatMul {
public:
    struct Config {
        bool use_simd = true;
        bool use_threading = false;
        int num_threads = 1;
    };

    struct Stats {
        int64_t num_ops = 0;
        double total_time = 0.0;
        int64_t simd_hits = 0;
        int64_t scalar_fallbacks = 0;
    };

private:
    Config config_;
    Stats stats_;

public:
    explicit Q4_K_MatMul(const Config& config = Config{})
        : config_(config) {}

    /**
     * @brief Q4_K矩阵乘法
     *
     * C = A (Q4_K) * B (INT8)
     *
     * @param A Q4_K量化矩阵
     * @param B INT8矩阵
     * @param C INT32输出矩阵
     * @param M A的行数
     * @param N B的列数
     * @param K 公共维度
     */
    void Multiply(
        const Q4_K_Block* A,
        const int8_t* B,
        int32_t* C,
        int64_t M, int64_t N, int64_t K);

    /**
     * @brief 获取统计信息
     */
    const Stats& GetStats() const { return stats_; }

    /**
     * @brief 重置统计信息
     */
    void ResetStats() { stats_ = Stats{}; }

private:
    /**
     * @brief 单行点积计算
     */
    int32_t ComputeDotProduct(
        const Q4_K_Block& a_block,
        const int8_t* b_row,
        int64_t K);
};

inline void Q4_K_MatMul::Multiply(
    const Q4_K_Block* A,
    const int8_t* B,
    int32_t* C,
    int64_t M, int64_t N, int64_t K) {

    const int64_t QK_K = 256;
    const int64_t num_blocks_K = (K + QK_K - 1) / QK_K;

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int32_t sum = 0;

            // 计算一个输出元素
            // C[m,n] = sum_k(A[m,k] * B[k,n])

            for (int64_t block = 0; block < num_blocks_K; ++block) {
                int64_t k_start = block * QK_K;
                int64_t k_end = std::min(k_start + QK_K, K);

                // 获取A的当前块
                const Q4_K_Block& a_block = A[m * num_blocks_K + block];

                // 计算点积
                int64_t block_size = k_end - k_start;
                const int8_t* b_ptr = &B[k_start * N + n];

                sum += ComputeDotProduct(a_block, b_ptr, block_size);
            }

            C[m * N + n] = sum;
        }
    }

    stats_.num_ops += M * N * K;
}

inline int32_t Q4_K_MatMul::ComputeDotProduct(
    const Q4_K_Block& a_block,
    const int8_t* b_row,
    int64_t K) {

#ifdef __AVX2__
    if (config_.use_simd) {
        stats_.simd_hits++;
        return vec_dot_q4_k_int8_avx2(a_block, b_row, K);
    }
#endif

#ifdef __ARM_NEON
    if (config_.use_simd) {
        stats_.simd_hits++;
        return vec_dot_q4_k_int8_neon(a_block, b_row, K);
    }
#endif

    stats_.scalar_fallbacks++;
    return vec_dot_q4_k_int8(a_block, b_row, K);
}

} // namespace tensor
} // namespace dca