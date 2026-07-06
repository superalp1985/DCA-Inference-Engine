/**
 * 整数矩阵乘法实现
 *
 * 基于DCA约束的整数矩阵乘法实现
 * 支持SIMD优化和多种数据格式
 */

#include "integer_matmul.hpp"
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <chrono>
#include <thread>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace dca {
namespace tensor {

// ==================== IntegerMatrix ====================

IntegerMatrix::IntegerMatrix(const Config& config)
    : config_(config) {

    if (config_.rows <= 0 || config_.cols <= 0) {
        throw std::invalid_argument("Invalid matrix dimensions");
    }

    size_t num_elements = config_.rows * config_.cols;

    // 根据格式分配存储
    switch (config_.format) {
        case MatrixFormat::INT8:
            data_int8_.resize(num_elements, 0);
            break;
        case MatrixFormat::INT16:
        case MatrixFormat::Q8_8:
            data_int16_.resize(num_elements, 0);
            break;
        case MatrixFormat::INT32:
        case MatrixFormat::Q16_16:
            data_int32_.resize(num_elements, 0);
            break;
        case MatrixFormat::Q4_K:
            // Q4_K格式需要特殊处理
            data_int8_.resize((num_elements + 1) / 2, 0);  // 4-bit packed
            break;
        default:
            throw std::invalid_argument("Unsupported matrix format");
    }
}

template<>
int8_t IntegerMatrix::Get<int8_t>(int64_t row, int64_t col) const {
    if (row < 0 || row >= config_.rows || col < 0 || col >= config_.cols) {
        throw std::out_of_range("Matrix index out of range");
    }

    if (config_.format == MatrixFormat::INT8) {
        return data_int8_[row * config_.cols + col];
    } else if (config_.format == MatrixFormat::Q4_K) {
        // Q4_K格式：两个4-bit值打包在一个字节中
        size_t idx = row * config_.cols + col;
        size_t byte_idx = idx / 2;
        bool high_nibble = (idx % 2) == 1;
        int8_t byte = data_int8_[byte_idx];
        if (high_nibble) {
            return (byte >> 4) & 0x0F;
        } else {
            return byte & 0x0F;
        }
    }

    throw std::runtime_error("Format mismatch");
}

template<>
int16_t IntegerMatrix::Get<int16_t>(int64_t row, int64_t col) const {
    if (row < 0 || row >= config_.rows || col < 0 || col >= config_.cols) {
        throw std::out_of_range("Matrix index out of range");
    }

    if (config_.format == MatrixFormat::INT16 || config_.format == MatrixFormat::Q8_8) {
        return data_int16_[row * config_.cols + col];
    }

    throw std::runtime_error("Format mismatch");
}

template<>
int32_t IntegerMatrix::Get<int32_t>(int64_t row, int64_t col) const {
    if (row < 0 || row >= config_.rows || col < 0 || col >= config_.cols) {
        throw std::out_of_range("Matrix index out of range");
    }

    if (config_.format == MatrixFormat::INT32 || config_.format == MatrixFormat::Q16_16) {
        return data_int32_[row * config_.cols + col];
    }

    throw std::runtime_error("Format mismatch");
}

template<>
void IntegerMatrix::Set<int8_t>(int64_t row, int64_t col, int8_t value) {
    if (row < 0 || row >= config_.rows || col < 0 || col >= config_.cols) {
        throw std::out_of_range("Matrix index out of range");
    }

    if (config_.format == MatrixFormat::INT8) {
        data_int8_[row * config_.cols + col] = value;
    } else if (config_.format == MatrixFormat::Q4_K) {
        // Q4_K格式：打包4-bit值
        size_t idx = row * config_.cols + col;
        size_t byte_idx = idx / 2;
        bool high_nibble = (idx % 2) == 1;

        int8_t masked_value = value & 0x0F;
        int8_t current_byte = data_int8_[byte_idx];

        if (high_nibble) {
            data_int8_[byte_idx] = (current_byte & 0x0F) | (masked_value << 4);
        } else {
            data_int8_[byte_idx] = (current_byte & 0xF0) | masked_value;
        }
    } else {
        throw std::runtime_error("Format mismatch");
    }
}

template<>
void IntegerMatrix::Set<int16_t>(int64_t row, int64_t col, int16_t value) {
    if (row < 0 || row >= config_.rows || col < 0 || col >= config_.cols) {
        throw std::out_of_range("Matrix index out of range");
    }

    if (config_.format == MatrixFormat::INT16 || config_.format == MatrixFormat::Q8_8) {
        data_int16_[row * config_.cols + col] = value;
    } else {
        throw std::runtime_error("Format mismatch");
    }
}

template<>
void IntegerMatrix::Set<int32_t>(int64_t row, int64_t col, int32_t value) {
    if (row < 0 || row >= config_.rows || col < 0 || col >= config_.cols) {
        throw std::out_of_range("Matrix index out of range");
    }

    if (config_.format == MatrixFormat::INT32 || config_.format == MatrixFormat::Q16_16) {
        data_int32_[row * config_.cols + col] = value;
    } else {
        throw std::runtime_error("Format mismatch");
    }
}

const void* IntegerMatrix::GetData() const {
    switch (config_.format) {
        case MatrixFormat::INT8:
        case MatrixFormat::Q4_K:
            return data_int8_.data();
        case MatrixFormat::INT16:
        case MatrixFormat::Q8_8:
            return data_int16_.data();
        case MatrixFormat::INT32:
        case MatrixFormat::Q16_16:
            return data_int32_.data();
        default:
            return nullptr;
    }
}

void* IntegerMatrix::GetData() {
    return const_cast<void*>(const_cast<const IntegerMatrix*>(this)->GetData());
}

std::unique_ptr<IntegerMatrix> IntegerMatrix::ConvertTo(MatrixFormat target_format) const {
    Config target = config_;
    target.format = target_format;
    auto out = std::make_unique<IntegerMatrix>(target);

    for (int64_t r = 0; r < config_.rows; ++r) {
        for (int64_t c = 0; c < config_.cols; ++c) {
            int32_t value = 0;
            switch (config_.format) {
                case MatrixFormat::INT8:
                case MatrixFormat::Q4_K:
                    value = Get<int8_t>(r, c);
                    break;
                case MatrixFormat::INT16:
                case MatrixFormat::Q8_8:
                    value = Get<int16_t>(r, c);
                    break;
                case MatrixFormat::INT32:
                case MatrixFormat::Q16_16:
                    value = Get<int32_t>(r, c);
                    break;
                default:
                    value = 0;
            }

            switch (target_format) {
                case MatrixFormat::INT8:
                case MatrixFormat::Q4_K:
                    out->Set<int8_t>(r, c, static_cast<int8_t>(std::clamp(value, -128, 127)));
                    break;
                case MatrixFormat::INT16:
                case MatrixFormat::Q8_8:
                    out->Set<int16_t>(r, c, static_cast<int16_t>(std::clamp(value, -32768, 32767)));
                    break;
                case MatrixFormat::INT32:
                case MatrixFormat::Q16_16:
                    out->Set<int32_t>(r, c, value);
                    break;
                default:
                    break;
            }
        }
    }

    return out;
}

// ==================== IntegerMatMul ====================

IntegerMatMul::IntegerMatMul(const MatMulConfig& config)
    : config_(config) {
    // 初始化SIMD支持检测
#ifdef __AVX2__
    // AVX2支持
#endif
#ifdef __ARM_NEON
    // NEON支持
#endif
}

std::unique_ptr<IntegerMatrix> IntegerMatMul::Multiply(
    const IntegerMatrix& A,
    const IntegerMatrix& B) {

    // 验证输入
    if (!A.IsValid() || !B.IsValid()) {
        throw std::invalid_argument("Invalid input matrices");
    }

    // 验证维度
    if (A.GetCols() != B.GetRows()) {
        throw std::invalid_argument("Matrix dimension mismatch for multiplication");
    }

    auto start = std::chrono::high_resolution_clock::now();

    std::unique_ptr<IntegerMatrix> result;

    // 根据格式选择实现
    if (A.GetFormat() == MatrixFormat::INT8 && B.GetFormat() == MatrixFormat::INT8) {
        result = MultiplyInt8(A, B);
    } else if (A.GetFormat() == MatrixFormat::INT16 && B.GetFormat() == MatrixFormat::INT16) {
        result = MultiplyInt16(A, B);
    } else if (A.GetFormat() == MatrixFormat::Q4_K) {
        result = MultiplyQ4_K(A, B);
    } else {
        // 转换到通用格式
        result = MultiplyFixedPoint(A, B);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    // 更新统计
    stats_.num_ops += A.GetRows() * A.GetCols() * B.GetCols();
    stats_.total_time += elapsed;
    stats_.avg_time = stats_.total_time / (stats_.num_ops > 0 ? 1.0 : 1.0);

    return result;
}

std::unique_ptr<IntegerMatrix> IntegerMatMul::MultiplyInt8(
    const IntegerMatrix& A,
    const IntegerMatrix& B) {

    int64_t M = A.GetRows();
    int64_t N = B.GetCols();
    int64_t K = A.GetCols();

    // 创建输出矩阵（INT32累加器）
    IntegerMatrix::Config C_config;
    C_config.rows = M;
    C_config.cols = N;
    C_config.format = MatrixFormat::INT32;
    auto C = std::make_unique<IntegerMatrix>(C_config);

    const int8_t* A_data = static_cast<const int8_t*>(A.GetData());
    const int8_t* B_data = static_cast<const int8_t*>(B.GetData());
    int32_t* C_data = const_cast<int32_t*>(static_cast<const int32_t*>(C->GetData()));

    // 使用SIMD优化
    if (config_.use_simd) {
        MultiplyInt8SIMD(A_data, B_data, C_data, M, N, K);
    } else {
        MultiplyInt8Naive(A_data, B_data, C_data, M, N, K);
    }

    return C;
}

void IntegerMatMul::MultiplyInt8Naive(
    const int8_t* A_data,
    const int8_t* B_data,
    int32_t* C_data,
    int64_t M, int64_t N, int64_t K) {

    // 初始化输出为0
    std::fill(C_data, C_data + M * N, 0);

    // 矩阵乘法：C[M,N] = A[M,K] * B[K,N]
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int32_t sum = 0;
            for (int64_t k = 0; k < K; ++k) {
                // A[m,k] * B[k,n]
                int8_t a_val = A_data[m * K + k];
                int8_t b_val = B_data[k * N + n];
                sum += static_cast<int32_t>(a_val) * static_cast<int32_t>(b_val);
            }
            C_data[m * N + n] = sum;
        }
    }
}

void IntegerMatMul::MultiplyInt8SIMD(
    const int8_t* A_data,
    const int8_t* B_data,
    int32_t* C_data,
    int64_t M, int64_t N, int64_t K) {

#ifdef __AVX2__
    // AVX2实现
    // 使用256位SIMD寄存器，每次处理32个int8值

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; n += 32) {
            // 初始化累加器
            __m256i c_vec = _mm256_setzero_si256();

            for (int64_t k = 0; k < K; ++k) {
                // 加载A的一行
                __m256i a_vec = _mm256_set1_epi16(A_data[m * K + k]);

                // 加载B的一列（32个元素）
                __m256i b_vec = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(&B_data[k * N + n])
                );

                // 解包B的int8到int16
                __m256i b_low = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b_vec));
                __m256i b_high = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b_vec, 1));

                // 扩展A到int16
                __m256i a_low = _mm256_unpacklo_epi8(a_vec, _mm256_setzero_si256());
                __m256i a_high = _mm256_unpackhi_epi8(a_vec, _mm256_setzero_si256());

                // 乘法和累加
                c_vec = _mm256_add_epi32(c_vec, _mm256_madd_epi16(a_low, b_low));
                c_vec = _mm256_add_epi32(c_vec, _mm256_madd_epi16(a_high, b_high));
            }

            // 存储结果
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(&C_data[m * N + n]),
                c_vec
            );
        }
    }

#elif defined(__ARM_NEON)
    // ARM NEON实现
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; n += 16) {
            int32x4_t c_vec0 = vdupq_n_s32(0);
            int32x4_t c_vec1 = vdupq_n_s32(0);
            int32x4_t c_vec2 = vdupq_n_s32(0);
            int32x4_t c_vec3 = vdupq_n_s32(0);

            for (int64_t k = 0; k < K; ++k) {
                int8_t a_val = A_data[m * K + k];

                int8x16_t b_vec = vld1q_s8(&B_data[k * N + n]);

                int16x8_t b_low = vmovl_s8(vget_low_s8(b_vec));
                int16x8_t b_high = vmovl_s8(vget_high_s8(b_vec));

                int16x8_t a_vec = vmovl_n_s8(a_val);

                c_vec0 = vmlal_s16(c_vec0, vget_low_s16(a_vec), vget_low_s16(b_low));
                c_vec1 = vmlal_s16(c_vec1, vget_high_s16(a_vec), vget_high_s16(b_low));
                c_vec2 = vmlal_s16(c_vec2, vget_low_s16(a_vec), vget_low_s16(b_high));
                c_vec3 = vmlal_s16(c_vec3, vget_high_s16(a_vec), vget_high_s16(b_high));
            }

            vst1q_s32(&C_data[m * N + n], c_vec0);
            vst1q_s32(&C_data[m * N + n + 4], c_vec1);
            vst1q_s32(&C_data[m * N + n + 8], c_vec2);
            vst1q_s32(&C_data[m * N + n + 12], c_vec3);
        }
    }
#else
    // 回退到朴素实现
    MultiplyInt8Naive(A_data, B_data, C_data, M, N, K);
#endif
}

std::unique_ptr<IntegerMatrix> IntegerMatMul::MultiplyInt16(
    const IntegerMatrix& A,
    const IntegerMatrix& B) {

    int64_t M = A.GetRows();
    int64_t N = B.GetCols();
    int64_t K = A.GetCols();

    // 创建输出矩阵（INT32累加器）
    IntegerMatrix::Config C_config;
    C_config.rows = M;
    C_config.cols = N;
    C_config.format = MatrixFormat::INT32;
    auto C = std::make_unique<IntegerMatrix>(C_config);

    const int16_t* A_data = static_cast<const int16_t*>(A.GetData());
    const int16_t* B_data = static_cast<const int16_t*>(B.GetData());
    int32_t* C_data = const_cast<int32_t*>(static_cast<const int32_t*>(C->GetData()));

    // 使用SIMD优化
    if (config_.use_simd) {
        MultiplyInt16SIMD(A_data, B_data, C_data, M, N, K);
    } else {
        // 朴素实现
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                int32_t sum = 0;
                for (int64_t k = 0; k < K; ++k) {
                    sum += static_cast<int32_t>(A_data[m * K + k]) *
                           static_cast<int32_t>(B_data[k * N + n]);
                }
                C_data[m * N + n] = sum;
            }
        }
    }

    return C;
}

void IntegerMatMul::MultiplyInt16SIMD(
    const int16_t* A_data,
    const int16_t* B_data,
    int32_t* C_data,
    int64_t M, int64_t N, int64_t K) {

#ifdef __AVX2__
    // AVX2 INT16矩阵乘法
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; n += 8) {
            __m256i c_vec = _mm256_setzero_si256();

            for (int64_t k = 0; k < K; ++k) {
                __m256i a_vec = _mm256_set1_epi16(A_data[m * K + k]);
                __m256i b_vec = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(&B_data[k * N + n])
                );

                // 乘法-累加
                c_vec = _mm256_add_epi32(c_vec, _mm256_madd_epi16(a_vec, b_vec));
            }

            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(&C_data[m * N + n]),
                c_vec
            );
        }
    }
#else
    // 回退到朴素实现
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int32_t sum = 0;
            for (int64_t k = 0; k < K; ++k) {
                sum += static_cast<int32_t>(A_data[m * K + k]) *
                       static_cast<int32_t>(B_data[k * N + n]);
            }
            C_data[m * N + n] = sum;
        }
    }
#endif
}

std::unique_ptr<IntegerMatrix> IntegerMatMul::MultiplyFixedPoint(
    const IntegerMatrix& A,
    const IntegerMatrix& B) {

    auto A_int32 = A.ConvertTo(MatrixFormat::INT32);
    auto B_int32 = B.ConvertTo(MatrixFormat::INT32);

    IntegerMatrix::Config C_config;
    C_config.rows = A.GetRows();
    C_config.cols = B.GetCols();
    C_config.format = MatrixFormat::INT32;
    auto C = std::make_unique<IntegerMatrix>(C_config);

    for (int64_t m = 0; m < A.GetRows(); ++m) {
        for (int64_t n = 0; n < B.GetCols(); ++n) {
            int64_t sum = 0;
            for (int64_t k = 0; k < A.GetCols(); ++k) {
                sum += static_cast<int64_t>(A_int32->Get<int32_t>(m, k)) *
                       static_cast<int64_t>(B_int32->Get<int32_t>(k, n));
            }
            C->Set<int32_t>(m, n, static_cast<int32_t>(
                std::clamp<int64_t>(sum, INT32_MIN, INT32_MAX)));
        }
    }

    return C;
}

std::unique_ptr<IntegerMatrix> IntegerMatMul::MultiplyQ4_K(
    const IntegerMatrix& A,
    const IntegerMatrix& B) {

    // Q4_K量化矩阵乘法
    // 参考ggml的vec_dot_q4_k实现

    int64_t M = A.GetRows();
    int64_t N = B.GetCols();
    int64_t K = A.GetCols();

    // 创建输出矩阵
    IntegerMatrix::Config C_config;
    C_config.rows = M;
    C_config.cols = N;
    C_config.format = MatrixFormat::INT32;
    auto C = std::make_unique<IntegerMatrix>(C_config);

    int32_t* C_data = const_cast<int32_t*>(static_cast<const int32_t*>(C->GetData()));

    // Q4_K格式的矩阵乘法
    // 每个块256个权重，需要特殊处理
    const int64_t QK_K = 256;
    const int64_t num_blocks_K = (K + QK_K - 1) / QK_K;

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int32_t sum = 0;

            for (int64_t block = 0; block < num_blocks_K; ++block) {
                // 计算当前块的点积
                int64_t k_start = block * QK_K;
                int64_t k_end = std::min(k_start + QK_K, K);

                for (int64_t k = k_start; k < k_end; ++k) {
                    // 获取Q4_K格式的值
                    int8_t a_val = A.Get<int8_t>(m, k);
                    int8_t b_val = B.Get<int8_t>(k, n);

                    // 反量化和乘法
                    // 这里需要应用反量化公式: y = s * q - m
                    // 简化处理：直接使用量化值
                    sum += static_cast<int32_t>(a_val) * static_cast<int32_t>(b_val);
                }
            }

            C_data[m * N + n] = sum;
        }
    }

    return C;
}

std::vector<std::unique_ptr<IntegerMatrix>> IntegerMatMul::MultiplyBatch(
    const std::vector<IntegerMatrix>& A_batch,
    const IntegerMatrix& B) {

    std::vector<std::unique_ptr<IntegerMatrix>> results;
    results.reserve(A_batch.size());

    for (const auto& A : A_batch) {
        results.push_back(Multiply(A, B));
    }

    return results;
}

void IntegerMatMul::ResetStats() {
    stats_ = Stats{};
}

// ==================== 辅助函数 ====================

std::unique_ptr<IntegerMatrix> Transpose(const IntegerMatrix& matrix) {
    IntegerMatrix::Config result_config;
    result_config.rows = matrix.GetCols();
    result_config.cols = matrix.GetRows();
    result_config.format = matrix.GetFormat();

    auto result = std::make_unique<IntegerMatrix>(result_config);

    if (matrix.GetFormat() == MatrixFormat::INT16) {
        const int16_t* src = static_cast<const int16_t*>(matrix.GetData());
        int16_t* dst = const_cast<int16_t*>(static_cast<const int16_t*>(result->GetData()));

        for (int64_t i = 0; i < matrix.GetRows(); ++i) {
            for (int64_t j = 0; j < matrix.GetCols(); ++j) {
                dst[j * matrix.GetRows() + i] = src[i * matrix.GetCols() + j];
            }
        }
    } else if (matrix.GetFormat() == MatrixFormat::INT32) {
        const int32_t* src = static_cast<const int32_t*>(matrix.GetData());
        int32_t* dst = const_cast<int32_t*>(static_cast<const int32_t*>(result->GetData()));

        for (int64_t i = 0; i < matrix.GetRows(); ++i) {
            for (int64_t j = 0; j < matrix.GetCols(); ++j) {
                dst[j * matrix.GetRows() + i] = src[i * matrix.GetCols() + j];
            }
        }
    }

    return result;
}

std::unique_ptr<IntegerMatrix> Quantize(
    const IntegerMatrix& matrix,
    MatrixFormat target_format,
    const IntegerMatrix::QuantParams& params) {

    (void)matrix;
    (void)target_format;
    (void)params;

    // 实现量化逻辑
    // ...

    return nullptr;
}

std::unique_ptr<IntegerMatrix> Dequantize(
    const IntegerMatrix& matrix,
    MatrixFormat target_format) {

    (void)matrix;
    (void)target_format;

    // 实现反量化逻辑
    // ...

    return nullptr;
}

std::unique_ptr<IntegerMatrix> Normalize(
    const IntegerMatrix& matrix,
    const IntegerMatrix::QuantParams& params) {

    (void)matrix;
    (void)params;

    // 实现归一化逻辑
    // ...

    return nullptr;
}

} // namespace tensor
} // namespace dca
