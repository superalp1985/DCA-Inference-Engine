#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

namespace dca {
namespace core {

/**
 * Fixed-width machine word with explicit modulo arithmetic.
 *
 * The storage is unsigned so ordinary C++ overflow is defined.  Signed views
 * are provided only as interpretations of the same bit pattern.
 */
template<int BITS>
class Word {
    static_assert(BITS == 8 || BITS == 16 || BITS == 32 || BITS == 64,
                  "Word only supports 8, 16, 32, or 64 bits");

    using UnsignedType = std::conditional_t<BITS <= 8, uint8_t,
                         std::conditional_t<BITS <= 16, uint16_t,
                         std::conditional_t<BITS <= 32, uint32_t, uint64_t>>>;
    using WideUnsigned = std::conditional_t<BITS <= 32, uint64_t, uint64_t>;

    static constexpr UnsignedType MaskValue() {
        if constexpr (BITS == 64) {
            return std::numeric_limits<UnsignedType>::max();
        } else {
            return static_cast<UnsignedType>((WideUnsigned{1} << BITS) - 1);
        }
    }

    UnsignedType value_ = 0;

public:
    static constexpr UnsignedType MASK = MaskValue();

    constexpr Word() = default;

    template<typename T, typename = std::enable_if_t<std::is_integral<T>::value>>
    constexpr explicit Word(T v)
        : value_(static_cast<UnsignedType>(v) & MASK) {}

    static constexpr Word FromInt32(int32_t v) {
        return Word(v);
    }

    constexpr UnsignedType Value() const { return value_; }
    static constexpr int BitLength() { return BITS; }

    int32_t AsInt32() const {
        if constexpr (BITS == 8) {
            return static_cast<int8_t>(value_);
        } else if constexpr (BITS == 16) {
            return static_cast<int16_t>(value_);
        } else {
            return static_cast<int32_t>(value_);
        }
    }

    Word Add(const Word& other) const {
        return Word(static_cast<UnsignedType>(value_ + other.value_));
    }

    Word Sub(const Word& other) const {
        return Word(static_cast<UnsignedType>(value_ - other.value_));
    }

    Word Mul(const Word& other) const {
        if constexpr (BITS <= 32) {
            return Word(static_cast<UnsignedType>(
                (static_cast<uint64_t>(value_) * static_cast<uint64_t>(other.value_)) & MASK));
        } else {
            return Word(static_cast<UnsignedType>(value_ * other.value_));
        }
    }

    Word SaturatingAdd(const Word& other) const {
        if constexpr (BITS == 64) {
            const int64_t a = AsInt64();
            const int64_t b = other.AsInt64();
            if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
                return Word(std::numeric_limits<int64_t>::max());
            }
            if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
                return Word(std::numeric_limits<int64_t>::min());
            }
            return Word(a + b);
        } else {
            const int64_t a = AsInt64();
            const int64_t b = other.AsInt64();
            const int64_t min_val = -(int64_t{1} << (BITS - 1));
            const int64_t max_val = (int64_t{1} << (BITS - 1)) - 1;
            int64_t sum = a + b;
            if (sum > max_val) sum = max_val;
            if (sum < min_val) sum = min_val;
            return Word(sum);
        }
    }

    int64_t AsInt64() const {
        if constexpr (BITS == 64) {
            return static_cast<int64_t>(value_);
        } else {
            const uint64_t sign_bit = uint64_t{1} << (BITS - 1);
            uint64_t v = value_;
            if (v & sign_bit) {
                v |= ~static_cast<uint64_t>(MASK);
            }
            return static_cast<int64_t>(v);
        }
    }

    bool operator==(const Word& other) const { return value_ == other.value_; }
    bool operator!=(const Word& other) const { return value_ != other.value_; }
    bool operator<(const Word& other) const { return AsInt64() < other.AsInt64(); }
    bool operator<=(const Word& other) const { return AsInt64() <= other.AsInt64(); }
    bool operator>(const Word& other) const { return AsInt64() > other.AsInt64(); }
    bool operator>=(const Word& other) const { return AsInt64() >= other.AsInt64(); }

    Word operator&(const Word& other) const { return Word(value_ & other.value_); }
    Word operator|(const Word& other) const { return Word(value_ | other.value_); }
    Word operator^(const Word& other) const { return Word(value_ ^ other.value_); }
    Word operator~() const { return Word(static_cast<UnsignedType>(~value_)); }

    Word operator<<(int shift) const {
        if (shift <= 0) return *this;
        if (shift >= BITS) return Word(0);
        return Word(static_cast<UnsignedType>(value_ << shift));
    }

    Word operator>>(int shift) const {
        if (shift <= 0) return *this;
        if (shift >= BITS) return Word(0);
        return Word(static_cast<UnsignedType>(value_ >> shift));
    }

    Word& operator+=(const Word& other) { value_ = Add(other).value_; return *this; }
    Word& operator-=(const Word& other) { value_ = Sub(other).value_; return *this; }
    Word& operator*=(const Word& other) { value_ = Mul(other).value_; return *this; }
    Word& operator&=(const Word& other) { value_ &= other.value_; return *this; }
    Word& operator|=(const Word& other) { value_ |= other.value_; return *this; }
    Word& operator^=(const Word& other) { value_ ^= other.value_; return *this; }

    Word& operator++() { *this += Word(1); return *this; }
    Word operator++(int) { Word tmp = *this; ++(*this); return tmp; }
    Word& operator--() { *this -= Word(1); return *this; }
    Word operator--(int) { Word tmp = *this; --(*this); return tmp; }
};

using Word8 = Word<8>;
using Word16 = Word<16>;
using Word32 = Word<32>;
using Word64 = Word<64>;

} // namespace core
} // namespace dca
