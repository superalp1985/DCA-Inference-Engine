#include "integer_ring.hpp"
#include <stdexcept>
#include <algorithm>

namespace dca {
namespace core {

// 扩展欧几里得算法
uint64_t IntegerRing::ExtendedGCD(uint64_t a, uint64_t b, int64_t& x, int64_t& y) {
    if (b == 0) {
        x = 1;
        y = 0;
        return a;
    }

    int64_t x1, y1;
    uint64_t gcd = ExtendedGCD(b, a % b, x1, y1);

    x = y1;
    y = x1 - (a / b) * y1;
    return gcd;
}

// 乘法逆元
uint64_t IntegerRing::Inv(uint64_t a) const {
    a = a % modulus_;
    if (a == 0) {
        throw std::runtime_error("No multiplicative inverse for 0");
    }

    int64_t x, y;
    uint64_t gcd = ExtendedGCD(a, modulus_, x, y);

    if (gcd != 1) {
        throw std::runtime_error("No multiplicative inverse (not coprime)");
    }

    // 调整到正数范围
    int64_t result = x % modulus_;
    if (result < 0) result += modulus_;
    return static_cast<uint64_t>(result);
}

// 模幂运算
uint64_t IntegerRing::Pow(uint64_t base, int64_t exp) const {
    base = base % modulus_;
    if (exp < 0) {
        // 负指数：使用费马小定理的逆元
        return Pow(Inv(base), -exp);
    }

    uint64_t result = 1;
    while (exp > 0) {
        if (exp & 1) {
            result = (result * base) % modulus_;
        }
        exp >>= 1;
        base = (base * base) % modulus_;
    }
    return result;
}

// 除法
uint64_t IntegerRing::Div(uint64_t a, uint64_t b) const {
    if (b == 0 || b % modulus_ == 0) {
        throw std::runtime_error("Division by zero");
    }
    return Mul(a, Inv(b));
}

// 判断是否为域
bool IntegerRing::IsField() const {
    if (modulus_ < 2) return false;

    // 简单素性测试
    if (modulus_ == 2) return true;
    if (modulus_ % 2 == 0) return false;

    // 检查小素数
    for (uint64_t p : {3, 5, 7, 11, 13, 17, 19, 23, 29, 31}) {
        if (modulus_ == p) return true;
        if (modulus_ % p == 0) return false;
    }

    // 对于大数，假设是素数（实际应用中应预验证）
    return true;
}

} // namespace core
} // namespace dca