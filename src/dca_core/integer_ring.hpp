#pragma once

#include <cstdint>
#include <vector>
#include <stdexcept>

namespace dca {
namespace core {

/**
 * @brief 整数环 - 模运算支持
 */
class IntegerRing {
    uint64_t modulus_;

    static uint64_t ExtendedGCD(uint64_t a, uint64_t b, int64_t& x, int64_t& y);

public:
    explicit IntegerRing(uint64_t modulus) : modulus_(modulus) {
        if (modulus == 0) throw std::invalid_argument("Modulus must be positive");
    }

    uint64_t Modulus() const { return modulus_; }

    uint64_t Add(uint64_t a, uint64_t b) const {
        return ((a % modulus_) + (b % modulus_)) % modulus_;
    }

    uint64_t Sub(uint64_t a, uint64_t b) const {
        return ((a % modulus_) - (b % modulus_) + modulus_) % modulus_;
    }

    uint64_t Mul(uint64_t a, uint64_t b) const {
        return ((a % modulus_) * (b % modulus_)) % modulus_;
    }

    uint64_t Inv(uint64_t a) const;
    uint64_t Pow(uint64_t base, int64_t exp) const;
    uint64_t Div(uint64_t a, uint64_t b) const;

    bool IsField() const;
};

} // namespace core
} // namespace dca