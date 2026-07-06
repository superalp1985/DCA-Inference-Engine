#pragma once

#include "integer_ring.hpp"
#include "word.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dca {
namespace core {

template<int TOTAL_BITS, int FRACTION_BITS>
struct FixedPoint {
    static_assert(TOTAL_BITS > FRACTION_BITS, "invalid fixed-point layout");
    static_assert(TOTAL_BITS == 16 || TOTAL_BITS == 32 || TOTAL_BITS == 64,
                  "supported storage sizes are 16, 32, and 64 bits");

    using StorageType = std::conditional_t<TOTAL_BITS <= 16, int16_t,
                         std::conditional_t<TOTAL_BITS <= 32, int32_t, int64_t>>;
    using WideType = std::conditional_t<TOTAL_BITS <= 32, int64_t, long long>;

    static constexpr int WHOLE_BITS = TOTAL_BITS - FRACTION_BITS;
    static constexpr StorageType SCALE = static_cast<StorageType>(StorageType{1} << FRACTION_BITS);

    StorageType value = 0;

    constexpr FixedPoint() = default;
    constexpr explicit FixedPoint(StorageType raw) : value(raw) {}

    static FixedPoint FromFloat(float f) {
        return FixedPoint(static_cast<StorageType>(std::round(f * static_cast<float>(SCALE))));
    }

    float ToFloat() const {
        return static_cast<float>(value) / static_cast<float>(SCALE);
    }

    constexpr StorageType Value() const { return value; }

    FixedPoint operator+(const FixedPoint& other) const {
        return FixedPoint(static_cast<StorageType>(value + other.value));
    }

    FixedPoint operator-(const FixedPoint& other) const {
        return FixedPoint(static_cast<StorageType>(value - other.value));
    }

    FixedPoint operator*(const FixedPoint& other) const {
        int64_t product = static_cast<int64_t>(value) * static_cast<int64_t>(other.value);
        return FixedPoint(static_cast<StorageType>(product >> FRACTION_BITS));
    }

    FixedPoint operator/(const FixedPoint& other) const {
        if (other.value == 0) {
            throw std::runtime_error("Division by zero");
        }
        int64_t dividend = static_cast<int64_t>(value) << FRACTION_BITS;
        return FixedPoint(static_cast<StorageType>(dividend / other.value));
    }

    bool operator==(const FixedPoint& other) const { return value == other.value; }
    bool operator!=(const FixedPoint& other) const { return value != other.value; }
    bool operator<(const FixedPoint& other) const { return value < other.value; }
    bool operator<=(const FixedPoint& other) const { return value <= other.value; }
    bool operator>(const FixedPoint& other) const { return value > other.value; }
    bool operator>=(const FixedPoint& other) const { return value >= other.value; }
};

using Int8_8 = FixedPoint<16, 8>;
using Int16_16 = FixedPoint<32, 16>;
using Q8_8 = Int8_8;
using Q16_16 = Int16_16;

struct QuantParams {
    int32_t scale = 256;      // real = (q - zero_point) / scale
    int32_t zero_point = 0;
    int8_t bits = 8;

    QuantParams() = default;
    QuantParams(int32_t s, int32_t zp, int8_t b) : scale(s), zero_point(zp), bits(b) {}

    static QuantParams FromRange(float min_val, float max_val, int8_t bit_count = 8) {
        const int32_t qmin = -(1 << (bit_count - 1));
        const int32_t qmax = (1 << (bit_count - 1)) - 1;
        const float range = std::max(max_val - min_val, 1.0e-12f);
        int32_t s = static_cast<int32_t>(std::round((qmax - qmin) / range));
        if (s <= 0) s = 1;
        int32_t zp = static_cast<int32_t>(std::round(qmin - min_val * s));
        zp = std::clamp(zp, qmin, qmax);
        return QuantParams{s, zp, bit_count};
    }

    int32_t QMin() const { return -(1 << (bits - 1)); }
    int32_t QMax() const { return (1 << (bits - 1)) - 1; }

    int8_t Quantize(float real_value) const {
        const int32_t s = std::max<int32_t>(scale, 1);
        int32_t q = static_cast<int32_t>(std::round(real_value * s)) + zero_point;
        q = std::clamp(q, QMin(), QMax());
        return static_cast<int8_t>(q);
    }

    float Dequantize(int8_t q_value) const {
        const int32_t s = std::max<int32_t>(scale, 1);
        return static_cast<float>(static_cast<int32_t>(q_value) - zero_point) /
               static_cast<float>(s);
    }
};

class LinearQuantizer {
    QuantParams params_;

public:
    explicit LinearQuantizer(int bits = 8) {
        params_.bits = static_cast<int8_t>(bits);
    }

    void InitFromData(const float* data, size_t size) {
        if (size == 0) return;
        auto bounds = std::minmax_element(data, data + size);
        params_ = QuantParams::FromRange(*bounds.first, *bounds.second, params_.bits);
    }

    int8_t Quantize(float value) const { return params_.Quantize(value); }
    float Dequantize(int8_t value) const { return params_.Dequantize(value); }
    int32_t Scale() const { return params_.scale; }
    const QuantParams& Params() const { return params_; }
};

class IntegerRMSNorm {
    int32_t scale_ = 256;  // Q8.8
    float eps_ = 1.0e-6f;

    static int64_t IntSqrt(int64_t x) {
        if (x <= 0) return 0;
        int64_t r = x;
        int64_t prev = 0;
        while (r != prev) {
            prev = r;
            r = (r + x / r) / 2;
        }
        while ((r + 1) > 0 && (r + 1) <= x / (r + 1)) ++r;
        while (r > x / r) --r;
        return r;
    }

public:
    explicit IntegerRMSNorm(int32_t scale = 256, float eps = 1.0e-6f)
        : scale_(scale), eps_(eps) {}

    std::vector<Int16_16> Compute(const std::vector<Int16_16>& input) const {
        if (input.empty()) return {};

        int64_t sum_sq_q16 = 0;
        for (const auto& x : input) {
            int64_t v = x.Value();
            sum_sq_q16 += (v * v) >> 16;
        }

        int64_t mean_sq_q16 = sum_sq_q16 / static_cast<int64_t>(input.size());
        const int64_t eps_q16 = static_cast<int64_t>(eps_ * 65536.0f);
        int64_t rms_q8 = IntSqrt(std::max<int64_t>(mean_sq_q16 + eps_q16, 1));
        if (rms_q8 == 0) rms_q8 = 1;

        std::vector<Int16_16> out;
        out.reserve(input.size());
        for (const auto& x : input) {
            int64_t y = (static_cast<int64_t>(x.Value()) * scale_) / rms_q8;
            y <<= 8;
            y = std::clamp<int64_t>(y, std::numeric_limits<int32_t>::min(),
                                    std::numeric_limits<int32_t>::max());
            out.emplace_back(static_cast<int32_t>(y));
        }
        return out;
    }

    std::vector<Int16_16> Forward(const std::vector<Int16_16>& input) const {
        return Compute(input);
    }

    Int16_16 ComputeRMS(const std::vector<Int16_16>& input) const {
        if (input.empty()) return Int16_16::FromFloat(1.0f);
        int64_t sum_sq_q16 = 0;
        for (const auto& x : input) {
            int64_t v = x.Value();
            sum_sq_q16 += (v * v) >> 16;
        }
        int64_t mean_sq_q16 = sum_sq_q16 / static_cast<int64_t>(input.size());
        int64_t rms_q8 = IntSqrt(std::max<int64_t>(mean_sq_q16, 1));
        return Int16_16(static_cast<int32_t>(rms_q8 << 8));
    }
};

class IntegerActivation {
public:
    static int32_t ReLU(int32_t x) { return x > 0 ? x : 0; }

    static int16_t SiLU(int32_t x, int32_t scale = 256) {
        const int32_t three = 3 * scale;
        if (x >= three) {
            return static_cast<int16_t>(std::clamp<int32_t>(x, INT16_MIN, INT16_MAX));
        }
        if (x <= -three) {
            return 0;
        }
        int32_t sigmoid_q15 = 16384 + (x * 5461) / std::max(scale, 1);
        sigmoid_q15 = std::clamp(sigmoid_q15, 0, 32767);
        int32_t y = (x * sigmoid_q15) >> 15;
        return static_cast<int16_t>(std::clamp<int32_t>(y, INT16_MIN, INT16_MAX));
    }

    static int32_t GELU(int32_t x, int32_t scale = 256) {
        if (x <= -3 * scale) return 0;
        if (x >= 3 * scale) return x;
        int64_t y = static_cast<int64_t>(x + 3 * scale) * x / (6 * std::max(scale, 1));
        return static_cast<int32_t>(std::clamp<int64_t>(y, INT32_MIN, INT32_MAX));
    }

    static int16_t Sigmoid(int32_t x) {
        if (x >= 8) return 127;
        if (x <= -8) return 0;
        return static_cast<int16_t>(std::clamp(64 + x / 8, 0, 127));
    }

    static int16_t Tanh(int32_t x) {
        if (x >= 8) return 127;
        if (x <= -8) return -127;
        return static_cast<int16_t>(std::clamp(x / 8, -127, 127));
    }
};

} // namespace core
} // namespace dca
