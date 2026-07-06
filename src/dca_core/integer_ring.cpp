#include "integer_ring.hpp"
#include <algorithm>

namespace dca {
namespace core {

uint64_t IntegerRing::ExtendedGCD(uint64_t a, uint64_t b, int64_t& x, int64_t& y) {
    if (b == 0) {
        x = 1;
        y = 0;
        return a;
    }
    int64_t x1, y1;
    uint64_t gcd = ExtendedGCD(b, a % b, x1, y1);
    x = y1;
    y = x1 - static_cast<int64_t>(a / b) * y1;
    return gcd;
}

uint64_t IntegerRing::Inv(uint64_t a) const {
    a = a % modulus_;
    int64_t x, y;
    uint64_t gcd = ExtendedGCD(a, modulus_, x, y);

    if (gcd != 1) {
        throw std::runtime_error("Multiplicative inverse does not exist");
    }

    int64_t result = x % static_cast<int64_t>(modulus_);
    if (result < 0) result += modulus_;
    return static_cast<uint64_t>(result);
}

uint64_t IntegerRing::Pow(uint64_t base, int64_t exp) const {
    if (exp < 0) {
        base = Inv(base);
        exp = -exp;
    }

    uint64_t result = 1;
    base = base % modulus_;

    while (exp > 0) {
        if (exp % 2 == 1) {
            result = (result * base) % modulus_;
        }
        exp = exp >> 1;
        base = (base * base) % modulus_;
    }

    return result;
}

uint64_t IntegerRing::Div(uint64_t a, uint64_t b) const {
    return Mul(a, Inv(b));
}

bool IntegerRing::IsField() const {
    if (modulus_ < 2) return false;

    // 简单素性检查
    if (modulus_ == 2) return true;

    // 检查小素数
    for (int p : {3, 5, 7, 11, 13, 17, 19, 23, 29, 31}) {
        if (modulus_ == static_cast<uint64_t>(p)) return true;
        if (modulus_ % p == 0) return false;
    }

    return true; // 假设是素数
}

} // namespace core
} // namespace dca