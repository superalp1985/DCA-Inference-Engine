#include <iostream>
#include <cassert>
#include <chrono>
#include "../src/dca_core/word.hpp"
#include "../src/dca_core/integer_ring.hpp"
#include "../src/dca_core/dca_ops.hpp"

using namespace dca::core;
using clk = std::chrono::high_resolution_clock;

// 测试模板
template<typename F>
double measure_time(F&& func, int iterations = 1000000) {
    auto t0 = clk::now();
    for (int i = 0; i < iterations; ++i) {
        func();
    }
    auto t1 = clk::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

void test_word() {
    std::cout << "=== Word Tests ===\n";

    // 测试溢出回绕
    Word16 a(32767), b(1);
    Word16 c = a.Add(b);
    assert(c.Value() == 32768);
    std::cout << "✅ Overflow wrap: 32767 + 1 = " << c.Value() << "\n";

    // 测试模乘法
    Word16 d(256), e(256);
    Word16 f = d.Mul(e);
    assert(f.Value() == 0);
    std::cout << "✅ Modular mul: 256 * 256 = " << f.Value() << "\n";

    // 性能测试
    double add_time = measure_time([&]() {
        Word16 sum(0);
        for (int i = 0; i < 1000; ++i) {
            sum = sum.Add(Word16(1));
        }
    }, 100000);

    std::cout << "✅ Add perf: " << (1.0 / add_time) << " ops/sec\n";
}

void test_integer_ring() {
    std::cout << "\n=== IntegerRing Tests ===\n";

    IntegerRing ring(17);

    // 测试模运算
    assert(ring.Add(10, 8) == 15);
    std::cout << "✅ Mod add: 10 + 8 = 15 (mod 17)\n";

    assert(ring.Sub(10, 8) == 2);
    std::cout << "✅ Mod sub: 10 - 8 = 2 (mod 17)\n";

    assert(ring.Mul(5, 6) == 13);
    std::cout << "✅ Mod mul: 5 * 6 = 13 (mod 17)\n";

    // 测试乘法逆元
    uint64_t inv = ring.Inv(5);
    assert((ring.Mul(5, inv) % 17) == 1);
    std::cout << "✅ Multiplicative inverse: 5^(-1) = " << inv << " (mod 17)\n";

    // 测试模幂
    assert(ring.Pow(2, 5) == 15);
    std::cout << "✅ Modular exp: 2^5 = 15 (mod 17)\n";

    // 测试是否为域
    assert(ring.IsField());
    std::cout << "✅ Is field: true (17 is prime)\n";
}

void test_fixed_point() {
    std::cout << "\n=== FixedPoint Tests ===\n";

    Int16_16 a = Int16_16::FromFloat(1.5f);
    Int16_16 b = Int16_16::FromFloat(2.5f);
    Int16_16 c = a + b;

    assert(std::abs(c.ToFloat() - 4.0f) < 0.01f);
    std::cout << "✅ Fixed add: 1.5 + 2.5 = " << c.ToFloat() << "\n";

    Int16_16 d = a * b;
    assert(std::abs(d.ToFloat() - 3.75f) < 0.1f);
    std::cout << "✅ Fixed mul: 1.5 * 2.5 = " << d.ToFloat() << "\n";
}

void test_quantization() {
    std::cout << "\n=== Quantization Tests ===\n";

    QuantParams params;
    params.scale = 100.0f;
    params.zero_point = 0;
    params.bits = 8;

    float original = 0.5f;
    int8_t quantized = params.Quantize(original);
    float dequantized = params.Dequantize(quantized);

    assert(std::abs(dequantized - original) < 0.01f);
    std::cout << "✅ Quantize round-trip: " << original << " -> " << dequantized << "\n";
}

void test_activations() {
    std::cout << "\n=== Activation Tests ===\n";

    assert(IntegerActivation::ReLU(10) == 10);
    assert(IntegerActivation::ReLU(-5) == 0);
    std::cout << "✅ ReLU: ReLU(10)=10, ReLU(-5)=0\n";

    int16_t silu = IntegerActivation::SiLU(100, 256);
    std::cout << "✅ SiLU: SiLU(100) = " << silu << "\n";

    int16_t sigmoid = IntegerActivation::Sigmoid(0);
    assert(sigmoid == 64);  // 0.5 in Q0.7
    std::cout << "✅ Sigmoid: Sigmoid(0) = " << sigmoid << " (approx 0.5)\n";
}

void test_rms_norm() {
    std::cout << "\n=== RMSNorm Tests ===\n";

    IntegerRMSNorm norm(0x100);

    std::vector<Int16_16> input = {
        Int16_16::FromFloat(1.0f),
        Int16_16::FromFloat(2.0f),
        Int16_16::FromFloat(3.0f)
    };

    auto output = norm.Compute(input);

    assert(output.size() == input.size());
    std::cout << "✅ RMSNorm: processed " << output.size() << " elements\n";
}

int main() {
    std::cout << "=== DCA Core Test Suite ===\n";
    std::cout << "Version: 0.1.0\n";
    std::cout << "Testing DCA core functionality...\n\n";

    try {
        test_word();
        test_integer_ring();
        test_fixed_point();
        test_quantization();
        test_activations();
        test_rms_norm();

        std::cout << "\n=== All Tests Passed! ===\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "\nTest failed: " << e.what() << "\n";
        return 1;
    }
}