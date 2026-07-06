#pragma once

#include "../dca_core/dca_ops.hpp"
#include <vector>
#include <memory>

namespace dca {
namespace simd {

/**
 * @brief SIMD平台检测
 */
class SIMDPlatform {
public:
    static bool HasAVX512() {
#ifdef __AVX512F__
        return true;
#else
        return false;
#endif
    }

    static bool HasAVX2() {
#ifdef __AVX2__
        return true;
#else
        return false;
#endif
    }

    static bool HasNEON() {
#ifdef __ARM_NEON
        return true;
#else
        return false;
#endif
    }

    static bool HasSVE() {
#ifdef __ARM_FEATURE_SVE
        return true;
#else
        return false;
#endif
    }

    static std::string GetPlatformName() {
        if (HasAVX512()) return "AVX-512";
        if (HasAVX2()) return "AVX2";
        if (HasSVE()) return "SVE";
        if (HasNEON()) return "NEON";
        return "Scalar";
    }
};

/**
 * @brief 整数点积（标量版本 - 回退）
 */
inline int32_t scalar_dot_product_int8(const int8_t* a, const int8_t* b, size_t n) {
    int32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * b[i];
    }
    return sum;
}

/**
 * @brief 整数点积（AVX-512版本）
 */
#ifdef __AVX512F__
#include <immintrin.h>

inline int32_t avx512_dot_product_int8(const int8_t* a, const int8_t* b, size_t n) {
    __m512i sum = _mm512_setzero_si512();
    size_t i = 0;

    // 处理64个一组（512-bit = 64 × 8-bit）
    for (; i + 64 <= n; i += 64) {
        __m512i va = _mm512_loadu_si512(a + i);
        __m512i vb = _mm512_loadu_si512(b + i);

        // 无符号8-bit × 有符号8-bit → 16-bit
        __m512i prod = _mm512_maddubs_epi16(va, vb);

        // 16-bit累加到32-bit
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(prod, _mm512_set1_epi16(1)));
    }

    // 水平求和
    int32_t result = _mm512_reduce_add_epi32(sum);

    // 处理剩余元素
    for (; i < n; ++i) {
        result += a[i] * b[i];
    }

    return result;
}
#endif

/**
 * @brief 整数点积（AVX2版本）
 */
#ifdef __AVX2__
#include <immintrin.h>

inline int32_t avx2_dot_product_int8(const int8_t* a, const int8_t* b, size_t n) {
    __m256i sum = _mm256_setzero_si256();
    size_t i = 0;

    // 处理32个一组（256-bit = 32 × 8-bit）
    for (; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));

        // 8-bit → 16-bit扩展
        __m256i va16 = _mm256_cvtepi8_epi16(_mm256_cvtepi8_epi8(va));
        __m256i vb16 = _mm256_cvtepi8_epi16(_mm256_cvtepi8_epi8(vb));

        // 16-bit乘累加
        __m256i prod = _mm256_mullo_epi16(va16, vb16);

        // 累加
        sum = _mm256_add_epi16(sum, prod);
    }

    // 水平求和
    __m128i sum128 = _mm_add_epi16(
        _mm256_castsi256_si128(sum),
        _mm256_extracti128_si256(sum, 1));
    __m128i sum64 = _mm_add_epi16(sum128, _mm_unpackhi_epi64(sum128, sum128));
    __m128i sum32 = _mm_add_epi16(sum64, _mm_unpackhi_epi32(sum64, sum64));
    int32_t result = _mm_extract_epi16(sum32, 0) + _mm_extract_epi16(sum32, 1);

    // 处理剩余元素
    for (; i < n; ++i) {
        result += a[i] * b[i];
    }

    return result;
}
#endif

/**
 * @brief 整数点积（ARM NEON版本）
 */
#ifdef __ARM_NEON
#include <arm_neon.h>

inline int32_t neon_dot_product_int8(const int8_t* a, const int8_t* b, size_t n) {
    int32x4_t sum = vdupq_n_s32(0);
    size_t i = 0;

    // 处理16个一组（128-bit = 16 × 8-bit）
    for (; i + 16 <= n; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);

        // 8-bit → 16-bit扩展
        int16x8_t valow = vmovl_s8(vget_low_s8(va));
        int16x8_t vahigh = vmovl_high_s8(va);
        int16x8_t vblow = vmovl_s8(vget_low_s8(vb));
        int16x8_t vbhigh = vmovl_high_s8(vb);

        // 16-bit乘累加
        int16x8_t prodlow = vmulq_s16(valow, vblow);
        int16x8_t prodhigh = vmulq_s16(vahigh, vbhigh);

        // 16-bit → 32-bit扩展
        int32x4_t prodlow32 = vmovl_s16(vget_low_s16(prodlow));
        int32x4_t prodhigh32 = vmovl_high_s16(prodlow);

        // 32-bit累加
        sum = vaddq_s32(sum, prodlow32);
        sum = vaddq_s32(sum, prodhigh32);
    }

    // 水平求和
    int32_t result = vaddvq_s32(sum);

    // 处理剩余元素
    for (; i < n; ++i) {
        result += a[i] * b[i];
    }

    return result;
}
#endif

/**
 * @brief 通用整数点积（运行时分发）
 */
inline int32_t dot_product_int8(const int8_t* a, const int8_t* b, size_t n) {
#ifdef __AVX512F__
    return avx512_dot_product_int8(a, b, n);
#elif defined(__AVX2__)
    return avx2_dot_product_int8(a, b, n);
#elif defined(__ARM_NEON)
    return neon_dot_product_int8(a, b, n);
#else
    return scalar_dot_product_int8(a, b, n);
#endif
}

/**
 * @brief 量化矩阵乘法（SIMD优化）
 */
inline std::vector<int16_t> quantized_matmul_simd(
    const std::vector<int8_t>& A,
    const std::vector<int8_t>& B,
    const core::QuantParams& params_a,
    const core::QuantParams& params_b,
    size_t m, size_t n, size_t k) {

    std::vector<int16_t> C(m * n);

    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            // 计算点积
            const int8_t* a_ptr = A.data() + i * k;
            const int8_t* b_ptr = B.data() + j * k;

            int64_t dot = 0;
            size_t kk = 0;

            // 使用SIMD优化
#ifdef __AVX512F__
            for (; kk + 64 <= k; kk += 64) {
                dot += avx512_dot_product_int8(a_ptr + kk, b_ptr + kk, 64);
            }
#elif defined(__AVX2__)
            for (; kk + 32 <= k; kk += 32) {
                dot += avx2_dot_product_int8(a_ptr + kk, b_ptr + kk, 32);
            }
#elif defined(__ARM_NEON)
            for (; kk + 16 <= k; kk += 16) {
                dot += neon_dot_product_int8(a_ptr + kk, b_ptr + kk, 16);
            }
#endif

            // 处理剩余元素
            for (; kk < k; ++kk) {
                dot += (a_ptr[kk] - params_a.zero_point) * (b_ptr[kk] - params_b.zero_point);
            }

            // 应用缩放因子（Q16.16格式）
            int64_t scaled = dot * params_a.scale * params_b.scale;
            C[i * n + j] = static_cast<int16_t>(scaled >> 24); // Q16.16 → Q8.8
        }
    }

    return C;
}

} // namespace simd
} // namespace dca