#include <iostream>
#include <cstdint>
#include <ctime>

// DCA核心约束检查
#if defined(__FAST_MATH__) || defined(__FASTMATH__)
#error "Fast math is not allowed in DCA builds"
#endif

// 简单的Word实现（最小版本）
template<int BITS>
class Word {
    static_assert(BITS == 8 || BITS == 16 || BITS == 32 || BITS == 64);

    using UnsignedType = std::conditional_t<BITS <= 16, uint16_t, uint64_t>;
    static constexpr UnsignedType MASK = (UnsignedType(1) << BITS) - 1;

    UnsignedType value_;

public:
    constexpr Word() : value_(0) {}
    constexpr Word(UnsignedType v) : value_(v & MASK) {}

    constexpr UnsignedType Value() const { return value_; }

    // 模加法（无UB）
    Word<BITS> Add(const Word<BITS>& other) const {
        return Word<BITS>((value_ + other.value_) & MASK);
    }

    // 模乘法（无UB）
    Word<BITS> Mul(const Word<BITS>& other) const {
        if constexpr (BITS <= 16) {
            return Word<BITS>(
                static_cast<UnsignedType>(
                    (static_cast<uint32_t>(value_) * other.value_) & MASK
                )
            );
        } else {
            return Word<BITS>(
                static_cast<UnsignedType>(
                    (static_cast<uint64_t>(value_) * other.value_) & MASK
                )
            );
        }
    }
};

// 类型别名
using Word8 = Word<8>;
using Word16 = Word<16>;
using Word32 = Word<32>;
using Word64 = Word<64>;

// 测试整数溢出行为
bool test_overflow() {
    std::cout << "Testing integer overflow behavior..." << std::endl;

    Word16 a(32767);  // INT16_MAX
    Word16 b(1);
    Word16 c = a.Add(b);

    std::cout << "  32767 + 1 = " << c.Value() << " (should be -32768)" << std::endl;

    return c.Value() == 32768;  // 无符号表示
}

// 测试模乘法
bool test_multiplication() {
    std::cout << "Testing modular multiplication..." << std::endl;

    Word16 a(256);
    Word16 b(256);
    Word16 c = a.Mul(b);

    std::cout << "  256 * 256 = " << c.Value() << " (should be 0, mod 65536)" << std::endl;

    return c.Value() == 0;
}

// 性能测试
void benchmark_operations() {
    std::cout << "\n=== Performance Benchmark ===" << std::endl;

    const int N = 10000000;
    std::cout << "Running " << N << " operations..." << std::endl;

    // 加法基准
    clock_t start = clock();
    Word16 sum(0);
    for (int i = 0; i < N; ++i) {
        sum = sum.Add(Word16(1));
    }
    double add_time = double(clock() - start) / CLOCKS_PER_SEC;

    std::cout << "  Addition: " << add_time << "s, "
              << N / add_time << " ops/sec" << std::endl;

    // 乘法基准
    start = clock();
    Word16 prod(1);
    for (int i = 0; i < N; ++i) {
        prod = prod.Mul(Word16(2));
    }
    double mul_time = double(clock() - start) / CLOCKS_PER_SEC;

    std::cout << "  Multiplication: " << mul_time << "s, "
              << N / mul_time << " ops/sec" << std::endl;
}

int main() {
    std::cout << "=== DCA Transformer Minimal Test ===" << std::endl;
    std::cout << "Version: 0.1.0" << std::endl;
    std::cout << "Build: " << __DATE__ << " " << __TIME__ << std::endl;
    std::cout << std::endl;

    // 检查DCA约束
    std::cout << "=== DCA Constraints Check ===" << std::endl;
    std::cout << "Fast Math: "
              << "Disabled" << std::endl;
    std::cout << "Wrapv: "
              << (defined(__wrapv__) ? "Enabled" : "Disabled (WARNING)")
              << std::endl;
    std::cout << std::endl;

    // 运行测试
    bool all_pass = true;

    all_pass &= test_overflow();
    all_pass &= test_multiplication();

    std::cout << "\n=== Test Results ===" << std::endl;
    std::cout << (all_pass ? "✅ All tests passed!" : "❌ Some tests failed!")
              << std::endl;

    // 性能基准
    benchmark_operations();

    return all_pass ? 0 : 1;
}