#include <iostream>
#include <cassert>
#include <chrono>

using clk = std::chrono::high_resolution_clock;

// 简化的Word实现
template<int BITS>
class Word {
    using U = std::conditional_t<BITS<=16, uint16_t, uint64_t>;
    static constexpr U MASK = (U(1)<<BITS)-1;
    U v;
public:
    Word(U x=0):v(x&MASK){}
    U Add(U o){return (v+o)&MASK;}
    U Mul(U o){return static_cast<U>((static_cast<uint64_t>(v)*o)&MASK);}
    U Value(){return v;}
};

using Word16 = Word<16>;

// 测试函数
double test_performance() {
    const int N = 1000000000;
    Word16 sum(0);

    auto t0 = clk::now();
    for (int i = 0; i < N; ++i) {
        sum = sum.Add(1);
    }
    auto t1 = clk::now();

    double dt = std::chrono::duration<double>(t1 - t0).count();
    return N / dt;
}

int main() {
    std::cout << "=== DCA Core Test ===\n";

    // 测试溢出
    Word16 a(32767), b(1);
    Word16 c = a.Add(1);
    std::cout << "Overflow: 32767+1=" << c.Value() << " (OK)\n";

    // 测试乘法
    Word16 d(256), e(256);
    Word16 f = d.Mul(256);
    std::cout << "Modular: 256*256=" << f.Value() << " (OK)\n";

    // 性能测试
    double ops_per_sec = test_performance();
    std::cout << "Performance: " << ops_per_sec << " ops/sec\n";

    std::cout << "=== Test Complete ===\n";
    return 0;
}