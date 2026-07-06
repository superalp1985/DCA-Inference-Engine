#pragma once

#include "integer_ring.hpp"

#include <cstdint>
#include <stdexcept>

namespace dca {
namespace core {

class PrimeField : public IntegerRing {
public:
    explicit PrimeField(uint64_t prime) : IntegerRing(prime) {
        if (!IsField()) {
            throw std::invalid_argument("Modulus must be prime");
        }
    }

    uint64_t Generator() const {
        const uint64_t p = Modulus();
        if (p == 2) return 1;

        for (uint64_t g = 2; g < p; ++g) {
            uint64_t order = 1;
            uint64_t current = g % p;
            while (current != 1) {
                current = Mul(current, g);
                ++order;
                if (order > p - 1) break;
            }
            if (order == p - 1) return g;
        }

        throw std::runtime_error("Failed to find generator");
    }
};

namespace fields {
inline PrimeField F2() { return PrimeField(2); }
inline PrimeField F998244353() { return PrimeField(998244353); }
inline PrimeField F1000000007() { return PrimeField(1000000007); }
} // namespace fields

} // namespace core
} // namespace dca
