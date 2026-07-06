/**
 * 整数矩阵乘法库
 *
 * 基于DCA约束的整数矩阵乘法实现
 * 支持多种数据格式和SIMD优化
 *
 * 遵循DCA约束：
 * - 所有运算使用整数或定点数
 * - 明确的字长和边界条件
 * - 无数据丢失
 */

#pragma once

#include <vector>
#include <memory>
#include <cstdint>
#include <stdexcept>

namespace dca {
namespace tensor {

// ==================== 数据格式定义 ====================

/**
 * @brief 矩阵数据格式
 */
enum class MatrixFormat {
    INT8,      // 8位整数
    INT16,     // 16位整数
    INT32,     // 32位整数
    Q8_8,      // Q8.8定点数
    Q16_16,    // Q16.16定点数
    Q4_K,      // Q4_K量化格式
    Q8_0       // Q8_0量化格式
};

/**
 * @brief 矩阵布局
 */
enum class MatrixLayout {
    ROW_MAJOR,    // 行主序
    COL_MAJOR     // 列主序
};

// ==================== 矩阵类 ====================

/**
 * @brief 整数矩阵
 */
class IntegerMatrix {
public:
    // 配置
    struct Config {
        int64_t rows = 0;
        int64_t cols = 0;
        MatrixFormat format = MatrixFormat::INT16;
        MatrixLayout layout = MatrixLayout::ROW_MAJOR;
    };

private:
    Config config_;
    std::vector<int8_t> data_int8_;
    std::vector<int16_t> data_int16_;
    std::vector<int32_t> data_int32_;

public:
    // 量化参数（用于量化格式）
    struct QuantParams {
        int16_t scale = 256;      // 缩放因子
        int16_t zero_point = 0;   // 零点
    };

private:
    QuantParams quant_params_;

public:
    IntegerMatrix() = default;
    IntegerMatrix(const Config& config);

    // 获取配置
    const Config& GetConfig() const { return config_; }
    int64_t GetRows() const { return config_.rows; }
    int64_t GetCols() const { return config_.cols; }
    MatrixFormat GetFormat() const { return config_.format; }

    // 数据访问
    size_t GetElementCount() const { return config_.rows * config_.cols; }

    template<typename T>
    T Get(int64_t row, int64_t col) const;

    template<typename T>
    void Set(int64_t row, int64_t col, T value);

    // 获取原始数据指针
    const void* GetData() const;
    void* GetData();

    // 格式转换
    std::unique_ptr<IntegerMatrix> ConvertTo(MatrixFormat target_format) const;

    // 验证
    bool IsValid() const {
        return config_.rows > 0 && config_.cols > 0;
    }
};

// ==================== 矩阵乘法配置 ====================

/**
 * @brief 矩阵乘法配置
 */
struct MatMulConfig {
    // 输出格式
    MatrixFormat output_format = MatrixFormat::INT32;

    // 优化选项
    bool use_simd = true;
    bool use_threading = false;
    int num_threads = 1;

    // 累加器格式
    MatrixFormat accumulator_format = MatrixFormat::INT32;

    // 量化参数
    IntegerMatrix::QuantParams a_scale;
    IntegerMatrix::QuantParams b_scale;
    IntegerMatrix::QuantParams c_scale;
};

// ==================== 矩阵乘法类 ====================

/**
 * @brief 整数矩阵乘法器
 */
class IntegerMatMul {
public:
    // 统计信息
    struct Stats {
        int64_t num_ops = 0;        // 操作数
        double total_time = 0.0;    // 总时间
        double avg_time = 0.0;      // 平均时间
        int64_t simd_ops = 0;       // SIMD操作数
    };

private:
    MatMulConfig config_;
    Stats stats_;

public:
    explicit IntegerMatMul(const MatMulConfig& config = MatMulConfig{});
    ~IntegerMatMul() = default;

    // 矩阵乘法：C = A * B
    std::unique_ptr<IntegerMatrix> Multiply(
        const IntegerMatrix& A,
        const IntegerMatrix& B);

    // 批量矩阵乘法
    std::vector<std::unique_ptr<IntegerMatrix>> MultiplyBatch(
        const std::vector<IntegerMatrix>& A_batch,
        const IntegerMatrix& B);

    // 获取统计信息
    const Stats& GetStats() const { return stats_; }
    void ResetStats();

private:
    // INT8矩阵乘法
    std::unique_ptr<IntegerMatrix> MultiplyInt8(
        const IntegerMatrix& A,
        const IntegerMatrix& B);

    // INT16矩阵乘法
    std::unique_ptr<IntegerMatrix> MultiplyInt16(
        const IntegerMatrix& A,
        const IntegerMatrix& B);

    // 定点数矩阵乘法
    std::unique_ptr<IntegerMatrix> MultiplyFixedPoint(
        const IntegerMatrix& A,
        const IntegerMatrix& B);

    // Q4_K量化矩阵乘法（直接在量化格式上计算）
    std::unique_ptr<IntegerMatrix> MultiplyQ4_K(
        const IntegerMatrix& A,
        const IntegerMatrix& B);

    // SIMD优化实现
    void MultiplyInt8SIMD(
        const int8_t* A_data,
        const int8_t* B_data,
        int32_t* C_data,
        int64_t M, int64_t N, int64_t K);

    void MultiplyInt16SIMD(
        const int16_t* A_data,
        const int16_t* B_data,
        int32_t* C_data,
        int64_t M, int64_t N, int64_t K);

    // 基础实现（无SIMD）
    void MultiplyInt8Naive(
        const int8_t* A_data,
        const int8_t* B_data,
        int32_t* C_data,
        int64_t M, int64_t N, int64_t K);
};

// ==================== 辅助函数 ====================

/**
 * @brief 矩阵转置
 */
std::unique_ptr<IntegerMatrix> Transpose(const IntegerMatrix& matrix);

/**
 * @brief 矩阵量化
 */
std::unique_ptr<IntegerMatrix> Quantize(
    const IntegerMatrix& matrix,
    MatrixFormat target_format,
    const IntegerMatrix::QuantParams& params);

/**
 * @brief 矩阵反量化
 */
std::unique_ptr<IntegerMatrix> Dequantize(
    const IntegerMatrix& matrix,
    MatrixFormat target_format);

/**
 * @brief 矩阵归一化
 */
std::unique_ptr<IntegerMatrix> Normalize(
    const IntegerMatrix& matrix,
    const IntegerMatrix::QuantParams& params);

} // namespace tensor
} // namespace dca
