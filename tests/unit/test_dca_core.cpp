#include <gtest/gtest.h>
#include "dca_core/word.hpp"
#include "dca_core/finite_field.hpp"
#include "dca_core/dca_ops.hpp"

using namespace dca::core;

// ==================== Word Tests ====================

TEST(Word8Test, Construction) {
    Word8 w(127);
    EXPECT_EQ(w.Value(), 127);

    Word8 w2(256);  // 应该被截断
    EXPECT_EQ(w2.Value(), 0);  // 256 % 256 = 0
}

TEST(Word8Test, ModAddition) {
    Word8 a(200);
    Word8 b(100);
    Word8 c = a.Add(b);  // (200 + 100) % 256 = 300 % 256 = 44
    EXPECT_EQ(c.Value(), 44);
}

TEST(Word8Test, SaturatingAddition) {
    Word8 a(200);
    Word8 b(100);
    Word8 c = a.SaturatingAdd(b);  // 应该饱和到最大值
    EXPECT_EQ(c.Value(), 127);  // int8_t最大值
}

TEST(Word8Test, ModMultiplication) {
    Word8 a(16);
    Word8 b(16);
    Word8 c = a.Mul(b);  // (16 * 16) % 256 = 256 % 256 = 0
    EXPECT_EQ(c.Value(), 0);
}

TEST(Word8Test, Comparison) {
    Word8 a(10);
    Word8 b(20);

    EXPECT_TRUE(a < b);
    EXPECT_TRUE(b > a);
    EXPECT_TRUE(a <= b);
    EXPECT_TRUE(b >= a);
    EXPECT_TRUE(a == a);
    EXPECT_TRUE(a != b);
}

TEST(Word8Test, BitwiseOps) {
    Word8 a(0b10101010);
    Word8 b(0b11001100);

    EXPECT_EQ((a & b).Value(), 0b10001000);
    EXPECT_EQ((a | b).Value(), 0b11101110);
    EXPECT_EQ((a ^ b).Value(), 0b01100110);
    EXPECT_EQ((~a).Value(), 0b01010101 & 0xFF);
}

// ==================== IntegerRing Tests ====================

TEST(IntegerRingTest, Construction) {
    IntegerRing ring(17);
    EXPECT_EQ(ring.Modulus(), 17);
}

TEST(IntegerRingTest, ModAddition) {
    IntegerRing ring(17);
    EXPECT_EQ(ring.Add(10, 8), 15);  // (10 + 8) % 17 = 15
    EXPECT_EQ(ring.Add(10, 10), 3);  // (10 + 10) % 17 = 3
}

TEST(IntegerRingTest, ModSubtraction) {
    IntegerRing ring(17);
    EXPECT_EQ(ring.Sub(10, 8), 2);   // (10 - 8) % 17 = 2
    EXPECT_EQ(ring.Sub(8, 10), 15);  // (8 - 10) % 17 = 15
}

TEST(IntegerRingTest, ModMultiplication) {
    IntegerRing ring(17);
    EXPECT_EQ(ring.Mul(5, 6), 13);   // (5 * 6) % 17 = 30 % 17 = 13
}

TEST(IntegerRingTest, MultiplicativeInverse) {
    IntegerRing ring(17);
    EXPECT_EQ(ring.Inv(5), 7);  // 5 * 7 = 35 ≡ 1 (mod 17)
}

TEST(IntegerRingTest, ModularExponentiation) {
    IntegerRing ring(17);
    EXPECT_EQ(ring.Pow(2, 5), 15);  // 2^5 = 32 ≡ 15 (mod 17)
}

TEST(IntegerRingTest, Division) {
    IntegerRing ring(17);
    EXPECT_EQ(ring.Div(10, 5), 2);  // 10 / 5 = 2 (mod 17)
}

// ==================== PrimeField Tests ====================

TEST(PrimeFieldTest, IsField) {
    PrimeField field(17);
    EXPECT_TRUE(field.IsField());
}

TEST(PrimeFieldTest, Generator) {
    PrimeField field(17);
    int64_t g = field.Generator();
    // 3是17的本原元
    EXPECT_EQ(g, 3);
}

// ==================== FixedPoint Tests ====================

TEST(FixedPointTest, Construction) {
    Int16_16 fp(1 << 16);  // 1.0
    EXPECT_FLOAT_EQ(fp.ToFloat(), 1.0f);
}

TEST(FixedPointTest, FromFloat) {
    auto fp = Int16_16::FromFloat(1.5f);
    EXPECT_FLOAT_EQ(fp.ToFloat(), 1.5f);
}

TEST(FixedPointTest, Addition) {
    auto a = Int16_16::FromFloat(1.5f);
    auto b = Int16_16::FromFloat(2.5f);
    auto c = a + b;
    EXPECT_FLOAT_EQ(c.ToFloat(), 4.0f);
}

TEST(FixedPointTest, Multiplication) {
    auto a = Int16_16::FromFloat(2.0f);
    auto b = Int16_16::FromFloat(3.0f);
    auto c = a * b;
    EXPECT_NEAR(c.ToFloat(), 6.0f, 0.01f);
}

TEST(FixedPointTest, Division) {
    auto a = Int16_16::FromFloat(6.0f);
    auto b = Int16_16::FromFloat(3.0f);
    auto c = a / b;
    EXPECT_NEAR(c.ToFloat(), 2.0f, 0.01f);
}

TEST(FixedPointTest, Comparison) {
    auto a = Int16_16::FromFloat(1.5f);
    auto b = Int16_16::FromFloat(2.5f);

    EXPECT_TRUE(a < b);
    EXPECT_TRUE(b > a);
    EXPECT_TRUE(a <= b);
    EXPECT_TRUE(b >= a);
    EXPECT_TRUE(a == a);
    EXPECT_TRUE(a != b);
}

// ==================== QuantParams Tests ====================

TEST(QuantParamsTest, FromRange) {
    auto params = QuantParams::FromRange(-1.0f, 1.0f, 8);
    EXPECT_GT(params.scale, 0);
}

TEST(QuantParamsTest, QuantizeDequantize) {
    QuantParams params(100, 0, 8);

    int8_t q = params.Quantize(0.5f);
    float f = params.Dequantize(q);

    EXPECT_NEAR(f, 0.5f, 0.01f);
}

// ==================== IntegerRMSNorm Tests ====================

TEST(IntegerRMSNormTest, Compute) {
    IntegerRMSNorm norm(0x100, 1e-6f);

    std::vector<Int16_16> input = {
        Int16_16::FromFloat(1.0f),
        Int16_16::FromFloat(2.0f),
        Int16_16::FromFloat(3.0f)
    };

    auto output = norm.Compute(input);

    EXPECT_EQ(output.size(), input.size());
}

// ==================== IntegerActivation Tests ====================

TEST(IntegerActivationTest, ReLU) {
    EXPECT_EQ(IntegerActivation::ReLU(10), 10);
    EXPECT_EQ(IntegerActivation::ReLU(-5), 0);
    EXPECT_EQ(IntegerActivation::ReLU(0), 0);
}

TEST(IntegerActivationTest, SiLU) {
    int32_t result = IntegerActivation::SiLU(100, 0x100);
    EXPECT_GT(result, 0);
}

TEST(IntegerActivationTest, GELU) {
    int32_t result = IntegerActivation::GELU(100, 0x100);
    EXPECT_GT(result, 0);
}

// ==================== Main ====================

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}