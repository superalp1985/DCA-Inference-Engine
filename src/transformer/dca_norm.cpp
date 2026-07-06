#include "dca_norm.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace dca {
namespace transformer {

int64_t IntSqrtFloor(int64_t value) {
    if (value <= 0) return 0;
    int64_t lo = 1;
    int64_t hi = std::min<int64_t>(value, 3037000499LL);
    int64_t ans = 0;
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (mid <= value / mid) {
            ans = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return ans;
}

std::vector<int64_t> RMSNormQ8_8ToQ16(
    const std::vector<int16_t>& input_q8_8,
    const std::vector<int32_t>& weight_q16,
    int32_t eps_q16) {
    if (input_q8_8.empty()) return {};
    if (weight_q16.size() != input_q8_8.size()) {
        throw std::invalid_argument("RMSNorm weight length must match input length");
    }

    int64_t sum_sq_q16 = 0;
    for (int16_t x : input_q8_8) {
        const int64_t wide = x;
        sum_sq_q16 += wide * wide;
    }

    const int64_t mean_sq_q16 =
        sum_sq_q16 / static_cast<int64_t>(input_q8_8.size());
    const int64_t rms_q8 = std::max<int64_t>(
        IntSqrtFloor(std::max<int64_t>(mean_sq_q16 + eps_q16, 1)),
        1);

    std::vector<int64_t> out(input_q8_8.size(), 0);
    for (size_t i = 0; i < input_q8_8.size(); ++i) {
        const int64_t numerator =
            static_cast<int64_t>(input_q8_8[i]) * static_cast<int64_t>(weight_q16[i]);
        out[i] = numerator / rms_q8;
    }
    return out;
}

std::vector<int16_t> SaturateQ16ToQ8_8(const std::vector<int64_t>& input_q16) {
    std::vector<int16_t> out(input_q16.size(), 0);
    for (size_t i = 0; i < input_q16.size(); ++i) {
        int64_t q8_8 = input_q16[i] >= 0
                           ? (input_q16[i] + (int64_t{1} << 7)) >> 8
                           : -(((-input_q16[i]) + (int64_t{1} << 7)) >> 8);
        q8_8 = std::clamp<int64_t>(
            q8_8,
            std::numeric_limits<int16_t>::min(),
            std::numeric_limits<int16_t>::max());
        out[i] = static_cast<int16_t>(q8_8);
    }
    return out;
}

} // namespace transformer
} // namespace dca
