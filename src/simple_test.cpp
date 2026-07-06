#include <iostream>
#include <cstdint>
#include <ctime>

using Word16 = Word<16>;

bool test_overflow() {
    Word16 a(32767);
    Word16 b(1);
    Word16 c = a.Add(b);
    return c.Value() == 32768;
}

bool test_multiplication() {
    Word16 a(256);
    Word16 b(256);
    Word16 c = a.Mul(b);
    return c.Value() == 0;
}

void benchmark() {
    const int N = 10000000;
    Word16 sum(0);
    for (int i = 0; i < N; ++i) sum = sum.Add(Word16(1));
    std::cout << N << " additions completed" << std::endl;
}

int main() {
    std::cout << "=== DCA Minimal Test ===" << std::endl;
    test_overflow();
    test_multiplication();
    benchmark();
    return 0;
}